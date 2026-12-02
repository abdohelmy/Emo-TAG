"""Trainer for audio emotion training."""

from .distributed import unwrap_model_for_generation
from .backbones import is_language_module, text_rotary_tensor
import math
import re
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from transformers import Trainer, TrainerCallback
from .config import (
    TIMESTAMP_STEP,
)

class WeightedSFTTrainer(Trainer):
    """
    Trainer with token-level auxiliary objectives:

    1) vanilla next-token CE over all assistant target tokens
    2) per-sample sum of CE over ground-truth start timestamp positions
    3) per-sample sum of CE over ground-truth end timestamp positions
    4) per-sample sum of restricted CE over emotion first-token candidates
    5) optional distance-based coefficient inside start/end timestamp CE
    6) categorical modality-masked emotion-token supervision
    7) always-masked timestamp supervision while timestamp CE is active

    LOSS_MODE can enable any non-empty combination of SFT, timestamp, and
    emotion objectives. Span losses are summed inside each sample and the
    resulting sample sums are averaged across the batch. When enabled, the
    complete SFT objective uses the ordinary unmasked forward. Restricted
    emotion CE uses a stochastic, audio-preserving view adapted to the target
    fields that are present. Each timestamp sample with textual context gets
    exactly one alternate row: it follows the selected emotion view or falls
    back to the original audio-only view. All required rows are batched into
    one alternate forward without duplicate sample rows.
    """

    MAX_LOGGED_EMOTION_SPANS = 4

    def __init__(
        self,
        *args,
        use_sft_loss=True,
        use_timestamp_loss=True,
        use_emotion_loss=True,
        sft_loss_weight=1.0,
        start_timestamp_loss_weight=1.0,
        end_timestamp_loss_weight=1.0,
        emotion_loss_weight=1.0,
        timestamp_distance_coeff_enabled=False,
        timestamp_distance_coeff_warmup_epochs=0.0,
        timestamp_distance_coeff_pivot_sec=0.75,
        timestamp_distance_coeff_min=0.25,
        timestamp_distance_coeff_max=4.0,
        timestamp_token_id_to_value=None,
        emotion_token_ids=None,
        timestamp_loss_warmup_epochs=0.0,
        emotion_loss_warmup_epochs=0.0,
        single_span_dataset_warmup_epochs=0.0,
        emotion_single_span_initial_weight=0.25,
        multi_span_aux_loss_disabled_epochs=2.0,
        multi_span_aux_loss_ramp_epochs=5.0,
        emotion_multi_span_initial_weight=0.5,
        timestamp_multi_span_initial_weight=0.25,
        lr_schedule_delay_epochs=0.0,
        log_emotion_source_attention=True,
        emotion_attention_log_every_n_steps=10,
        modality_mask_probability=0.70,
        modality_mask_start_epoch=0.0,
        modality_mask_tone_only_probability=0.50,
        modality_mask_tone_audio_probability=0.0,
        modality_mask_tone_speech_probability=0.50,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False
        self.use_sft_loss = bool(use_sft_loss)
        self.use_timestamp_loss = bool(use_timestamp_loss)
        self.use_emotion_loss = bool(use_emotion_loss)
        if not (
            self.use_sft_loss
            or self.use_timestamp_loss
            or self.use_emotion_loss
        ):
            raise ValueError("At least one training loss must be enabled.")

        self.sft_loss_weight = float(sft_loss_weight)
        self.start_timestamp_loss_weight = float(start_timestamp_loss_weight)
        self.end_timestamp_loss_weight = float(end_timestamp_loss_weight)
        self.emotion_loss_weight = float(emotion_loss_weight)
        self.timestamp_distance_coeff_enabled = bool(timestamp_distance_coeff_enabled)
        self.timestamp_distance_coeff_warmup_epochs = max(0.0, float(timestamp_distance_coeff_warmup_epochs))
        self.timestamp_distance_coeff_pivot_sec = max(1e-8, float(timestamp_distance_coeff_pivot_sec))
        self.timestamp_distance_coeff_min = max(0.0, float(timestamp_distance_coeff_min))
        self.timestamp_distance_coeff_max = max(self.timestamp_distance_coeff_min, float(timestamp_distance_coeff_max))
        self.timestamp_loss_warmup_epochs = max(0.0, float(timestamp_loss_warmup_epochs))
        self.emotion_loss_warmup_epochs = max(0.0, float(emotion_loss_warmup_epochs))
        self.single_span_dataset_warmup_epochs = max(
            0.0,
            float(single_span_dataset_warmup_epochs),
        )
        self.emotion_single_span_initial_weight = max(
            0.0,
            float(emotion_single_span_initial_weight),
        )
        self.multi_span_aux_loss_disabled_epochs = max(
            0.0,
            float(multi_span_aux_loss_disabled_epochs),
        )
        self.multi_span_aux_loss_ramp_epochs = max(
            0.0,
            float(multi_span_aux_loss_ramp_epochs),
        )
        self.emotion_multi_span_initial_weight = max(
            0.0,
            float(emotion_multi_span_initial_weight),
        )
        self.timestamp_multi_span_initial_weight = max(
            0.0,
            float(timestamp_multi_span_initial_weight),
        )
        self.lr_schedule_delay_epochs = max(
            0.0,
            float(lr_schedule_delay_epochs),
        )
        self.log_emotion_source_attention = bool(
            log_emotion_source_attention
        )
        self.emotion_attention_log_every_n_steps = max(
            1,
            int(emotion_attention_log_every_n_steps),
        )
        self.modality_mask_probability = float(
            modality_mask_probability
        )
        self.modality_mask_start_epoch = max(
            0.0,
            float(modality_mask_start_epoch),
        )
        self.modality_mask_tone_only_probability = float(
            modality_mask_tone_only_probability
        )
        self.modality_mask_tone_audio_probability = float(
            modality_mask_tone_audio_probability
        )
        self.modality_mask_tone_speech_probability = float(
            modality_mask_tone_speech_probability
        )
        for probability_name, probability_value in (
            (
                "MODALITY_MASK_PROBABILITY",
                self.modality_mask_probability,
            ),
            (
                "MODALITY_MASK_TONE_ONLY_PROBABILITY",
                self.modality_mask_tone_only_probability,
            ),
            (
                "MODALITY_MASK_TONE_AUDIO_PROBABILITY",
                self.modality_mask_tone_audio_probability,
            ),
            (
                "MODALITY_MASK_TONE_SPEECH_PROBABILITY",
                self.modality_mask_tone_speech_probability,
            ),
        ):
            if not 0.0 <= probability_value <= 1.0:
                raise ValueError(
                    f"{probability_name} must be between 0.0 and 1.0, "
                    f"got {probability_value}."
                )

        if not math.isclose(
            self.modality_mask_tone_audio_probability,
            0.0,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "MODALITY_MASK_TONE_AUDIO_PROBABILITY must be 0.0 "
                "because modality masking always preserves audio."
            )

        mask_choice_probability_sum = (
            self.modality_mask_tone_only_probability
            + self.modality_mask_tone_audio_probability
            + self.modality_mask_tone_speech_probability
        )
        if not math.isclose(
            mask_choice_probability_sum,
            1.0,
            rel_tol=1e-6,
            abs_tol=1e-6,
        ):
            raise ValueError(
                "The conditional modality-mask probabilities must sum to "
                f"1.0, got {mask_choice_probability_sum}."
            )

        timestamp_token_id_to_value = timestamp_token_id_to_value or {}
        sorted_items = sorted((int(k), float(v)) for k, v in timestamp_token_id_to_value.items())
        self.timestamp_token_ids_for_distance = [k for k, _ in sorted_items]
        self.timestamp_token_values_for_distance = [v for _, v in sorted_items]
        self.emotion_token_ids = tuple(
            dict.fromkeys(int(token_id) for token_id in (emotion_token_ids or []))
        )
        if self.use_emotion_loss and not self.emotion_token_ids:
            raise ValueError(
                "Restricted emotion loss requires at least one emotion token ID."
            )

        # Detached diagnostics are accumulated over every local microbatch
        # between normal Trainer log events. This makes the values meaningful
        # when gradient accumulation is enabled.
        self._training_diagnostic_sums = {}
        self._last_attention_probe_step = -1
        self._attention_probe_modules = None
        self._attention_probe_warning_printed = False

    def create_scheduler(self, num_training_steps, optimizer=None):
        """Create cosine decay after the single-span curriculum boundary.

        LR is held at its configured base value during the first curriculum
        stage. The cosine phase then receives the full remaining optimizer-step
        budget instead of decaying while only single-span samples are visible.
        """
        if self.lr_scheduler is not None:
            return self.lr_scheduler

        optimizer = self.optimizer if optimizer is None else optimizer
        if optimizer is None:
            raise ValueError("Cannot create LR scheduler before the optimizer.")

        total_steps = max(1, int(num_training_steps))
        total_epochs = max(1e-8, float(self.args.num_train_epochs))
        delay_fraction = min(
            1.0,
            self.lr_schedule_delay_epochs / total_epochs,
        )
        delay_steps = min(
            total_steps,
            int(math.ceil(total_steps * delay_fraction)),
        )

        # Preserve the original Transformers warmup + cosine behavior when no
        # single-span curriculum delay is configured.
        if delay_steps == 0:
            scheduler = super().create_scheduler(
                num_training_steps=num_training_steps,
                optimizer=optimizer,
            )
            if self.is_world_process_zero():
                print(
                    "[lr-schedule] standard warmup+cosine "
                    f"warmup_ratio={self.args.warmup_ratio}"
                )
            return scheduler

        def delayed_cosine_factor(current_step):
            current_step = int(current_step)
            if current_step <= delay_steps:
                return 1.0
            if delay_steps >= total_steps:
                return 1.0

            progress = (
                (current_step - delay_steps)
                / float(total_steps - delay_steps)
            )
            progress = min(1.0, max(0.0, progress))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        self.lr_scheduler = LambdaLR(
            optimizer,
            lr_lambda=delayed_cosine_factor,
            last_epoch=-1,
        )
        self._lr_schedule_delay_steps = delay_steps

        if self.is_world_process_zero():
            print(
                "[lr-schedule] "
                f"constant_steps={delay_steps} "
                f"cosine_steps={max(0, total_steps - delay_steps)} "
                f"delay_epochs={self.lr_schedule_delay_epochs}"
            )

        return self.lr_scheduler

    @staticmethod
    def _zero_like_loss(tensor):
        return tensor.sum() * 0.0

    def _current_epoch_float(self):
        # TrainerState.epoch is fractional during training and is restored when
        # resuming from a checkpoint. It can be None before the first update.
        epoch = getattr(self.state, "epoch", None)
        if epoch is None:
            return 0.0
        try:
            return float(epoch)
        except Exception:
            return 0.0

    @staticmethod
    def _scheduled_weight(initial_weight, maximum_weight, progress):
        maximum_weight = max(0.0, float(maximum_weight))
        if maximum_weight == 0.0:
            return 0.0
        initial_weight = min(
            maximum_weight,
            max(0.0, float(initial_weight)),
        )
        progress = min(1.0, max(0.0, float(progress)))
        return initial_weight + progress * (
            maximum_weight - initial_weight
        )

    def _auxiliary_loss_schedule(self):
        """Return the active weights and timestamp-coefficient state."""
        epoch = self._current_epoch_float()
        single_span_boundary = self.single_span_dataset_warmup_epochs

        if single_span_boundary > 0.0 and epoch < single_span_boundary:
            if epoch < self.emotion_loss_warmup_epochs:
                emotion_weight = 0.0
            else:
                ramp_duration = max(
                    1e-8,
                    single_span_boundary - self.emotion_loss_warmup_epochs,
                )
                emotion_weight = self._scheduled_weight(
                    initial_weight=self.emotion_single_span_initial_weight,
                    maximum_weight=self.emotion_loss_weight,
                    progress=(
                        epoch - self.emotion_loss_warmup_epochs
                    )
                    / ramp_duration,
                )

            timestamp_active = epoch >= self.timestamp_loss_warmup_epochs
            start_timestamp_weight = (
                self.start_timestamp_loss_weight
                if timestamp_active
                else 0.0
            )
            end_timestamp_weight = (
                self.end_timestamp_loss_weight
                if timestamp_active
                else 0.0
            )
            distance_coefficient_active = (
                timestamp_active
                and epoch >= self.timestamp_distance_coeff_warmup_epochs
            )
        else:
            multi_span_epoch = max(0.0, epoch - single_span_boundary)
            ramp_start = self.multi_span_aux_loss_disabled_epochs
            ramp_end = ramp_start + self.multi_span_aux_loss_ramp_epochs

            if multi_span_epoch < ramp_start:
                emotion_weight = 0.0
                start_timestamp_weight = 0.0
                end_timestamp_weight = 0.0
                distance_coefficient_active = False
            else:
                if self.multi_span_aux_loss_ramp_epochs <= 0.0:
                    ramp_progress = 1.0
                else:
                    ramp_progress = (
                        multi_span_epoch - ramp_start
                    ) / self.multi_span_aux_loss_ramp_epochs

                emotion_weight = self._scheduled_weight(
                    initial_weight=self.emotion_multi_span_initial_weight,
                    maximum_weight=self.emotion_loss_weight,
                    progress=ramp_progress,
                )
                start_timestamp_weight = self._scheduled_weight(
                    initial_weight=self.timestamp_multi_span_initial_weight,
                    maximum_weight=self.start_timestamp_loss_weight,
                    progress=ramp_progress,
                )
                end_timestamp_weight = self._scheduled_weight(
                    initial_weight=self.timestamp_multi_span_initial_weight,
                    maximum_weight=self.end_timestamp_loss_weight,
                    progress=ramp_progress,
                )
                distance_coefficient_active = (
                    multi_span_epoch >= ramp_end
                    and epoch
                    >= self.timestamp_distance_coeff_warmup_epochs
                )

        if not self.use_emotion_loss:
            emotion_weight = 0.0

        if not self.use_timestamp_loss:
            start_timestamp_weight = 0.0
            end_timestamp_weight = 0.0
            distance_coefficient_active = False

        timestamp_loss_active = (
            start_timestamp_weight > 0.0
            or end_timestamp_weight > 0.0
        )
        return {
            "start_timestamp_weight": start_timestamp_weight,
            "end_timestamp_weight": end_timestamp_weight,
            "emotion_weight": emotion_weight,
            "timestamp_loss_active": timestamp_loss_active,
            "distance_coefficient_active": (
                timestamp_loss_active
                and distance_coefficient_active
            ),
        }

    def _sample_modality_masked_samples(
        self,
        model,
        emotion_label_mask,
        audio_source_mask,
        speech_source_mask,
        tone_source_mask,
        speech_content_available,
        emotion_loss_active,
    ):
        """Select a masking view from the source fields actually available.

        The existing internal category tensors are retained for backward-
        compatible diagnostics and masked-forward planning:
          - tone_only_selected hides affective context;
          - tone_audio_selected is always false because audio is preserved;
          - tone_speech_selected hides affective context + speech.

        With a single textual source, tone_speech_selected represents the
        audio-only view: it hides whichever speech/affective-context source is
        available. When both textual sources are available, the configured
        two-way probabilities choose between tone-only and tone+speech views.
        """
        if emotion_label_mask is None:
            return None, None, None, 0

        batch_size = int(emotion_label_mask.size(0))
        tone_only_selected = torch.zeros(
            batch_size,
            device=emotion_label_mask.device,
            dtype=torch.bool,
        )
        tone_audio_selected = torch.zeros_like(tone_only_selected)
        tone_speech_selected = torch.zeros_like(tone_only_selected)

        if (
            not model.training
            or not emotion_loss_active
            or self.modality_mask_probability <= 0.0
            or self._current_epoch_float()
            < self.modality_mask_start_epoch
        ):
            return (
                tone_only_selected,
                tone_audio_selected,
                tone_speech_selected,
                0,
            )

        if (
            audio_source_mask is None
            or speech_source_mask is None
            or tone_source_mask is None
        ):
            raise ValueError(
                "Modality masking requires aligned audio, speech, and "
                "affective-context source masks."
            )

        if speech_content_available is None:
            informative_speech = speech_source_mask.bool().any(dim=-1)
        else:
            if (
                speech_content_available.dim() != 1
                or speech_content_available.numel() != batch_size
            ):
                raise ValueError(
                    "speech_content_available must have one value per sample."
                )
            informative_speech = speech_content_available.bool()

        has_emotion = emotion_label_mask.bool().any(dim=-1)
        has_audio = audio_source_mask.bool().any(dim=-1)
        has_speech = (
            speech_source_mask.bool().any(dim=-1)
            & informative_speech
        )
        has_affective_context = tone_source_mask.bool().any(dim=-1)

        common_eligibility = has_emotion & has_audio
        speech_and_context = (
            common_eligibility
            & has_speech
            & has_affective_context
        )
        speech_only = (
            common_eligibility
            & has_speech
            & ~has_affective_context
        )
        context_only = (
            common_eligibility
            & ~has_speech
            & has_affective_context
        )
        eligible = speech_and_context | speech_only | context_only
        eligible_count = int(eligible.sum().detach().cpu().item())
        if eligible_count == 0:
            return (
                tone_only_selected,
                tone_audio_selected,
                tone_speech_selected,
                0,
            )

        draws = torch.rand(
            batch_size,
            device=emotion_label_mask.device,
        )
        tone_only_boundary = (
            self.modality_mask_probability
            * self.modality_mask_tone_only_probability
        )

        # When both textual sources exist, choose between hiding affective
        # context alone and hiding both textual sources. With only one textual
        # source, masking that source is the only non-degenerate view that
        # preserves audio evidence.
        tone_only_selected = (
            speech_and_context & (draws < tone_only_boundary)
        )
        tone_speech_selected = (
            (
                speech_and_context
                & (draws >= tone_only_boundary)
                & (draws < self.modality_mask_probability)
            )
            | (
                (speech_only | context_only)
                & (draws < self.modality_mask_probability)
            )
        )

        selected_per_sample = (
            tone_only_selected.to(dtype=torch.int8)
            + tone_audio_selected.to(dtype=torch.int8)
            + tone_speech_selected.to(dtype=torch.int8)
        )
        if (selected_per_sample > 1).any():
            raise ValueError("Modality masking regimes must be disjoint.")

        return (
            tone_only_selected,
            tone_audio_selected,
            tone_speech_selected,
            eligible_count,
        )

    @staticmethod
    def _build_masked_forward_plan(
        timestamp_masked_samples,
        tone_only_masked_samples,
        tone_audio_masked_samples,
        tone_speech_masked_samples,
    ):
        """Batch one alternate row per timestamp sample without duplicates.

        Timestamp rows come first. When emotion masking selects the same
        sample, its exact audio-preserving view is reused for timestamp CE.
        Otherwise the timestamp row falls back to the original audio-only
        tone+speech mask. Only emotion-selected samples without a timestamp
        row are appended to the alternate batch.
        """
        sample_masks = {
            "timestamp_masked_samples": timestamp_masked_samples,
            "tone_only_masked_samples": tone_only_masked_samples,
            "tone_audio_masked_samples": tone_audio_masked_samples,
            "tone_speech_masked_samples": tone_speech_masked_samples,
        }
        reference = timestamp_masked_samples
        if reference is None:
            reference = next(
                (value for value in sample_masks.values() if value is not None),
                None,
            )
        if reference is None:
            raise ValueError(
                "A masked-forward plan requires at least one sample mask."
            )
        if reference.dim() != 1:
            raise ValueError("Masked-forward sample masks must be one-dimensional.")

        batch_size = int(reference.numel())
        device = reference.device
        normalized_masks = {}
        for name, sample_mask in sample_masks.items():
            if sample_mask is None:
                sample_mask = torch.zeros(
                    batch_size,
                    device=device,
                    dtype=torch.bool,
                )
            if sample_mask.dim() != 1 or sample_mask.numel() != batch_size:
                raise ValueError(f"{name} must have one value per sample.")
            normalized_masks[name] = sample_mask.to(
                device=device,
                dtype=torch.bool,
            )

        timestamp_masked_samples = normalized_masks[
            "timestamp_masked_samples"
        ]
        tone_only_masked_samples = normalized_masks[
            "tone_only_masked_samples"
        ]
        tone_audio_masked_samples = normalized_masks[
            "tone_audio_masked_samples"
        ]
        tone_speech_masked_samples = normalized_masks[
            "tone_speech_masked_samples"
        ]
        category_count = (
            tone_only_masked_samples.to(dtype=torch.int8)
            + tone_audio_masked_samples.to(dtype=torch.int8)
            + tone_speech_masked_samples.to(dtype=torch.int8)
        )
        if (category_count > 1).any():
            raise ValueError("Emotion masking regimes must be disjoint.")
        if tone_audio_masked_samples.any():
            raise ValueError(
                "Audio-hidden modality masking is disabled; "
                "tone_audio_masked_samples must be false."
            )

        emotion_masked_samples = (
            tone_only_masked_samples | tone_speech_masked_samples
        )

        timestamp_sample_indices = torch.nonzero(
            timestamp_masked_samples,
            as_tuple=False,
        ).squeeze(-1)
        emotion_sample_indices = torch.nonzero(
            emotion_masked_samples,
            as_tuple=False,
        ).squeeze(-1)

        extra_emotion_samples = (
            emotion_masked_samples & ~timestamp_masked_samples
        )
        extra_emotion_sample_indices = torch.nonzero(
            extra_emotion_samples,
            as_tuple=False,
        ).squeeze(-1)

        forward_sample_indices = torch.cat(
            (timestamp_sample_indices, extra_emotion_sample_indices),
            dim=0,
        )
        timestamp_row_count = int(timestamp_sample_indices.numel())
        extra_emotion_row_count = int(
            extra_emotion_sample_indices.numel()
        )

        timestamp_tone_only_samples = (
            tone_only_masked_samples.index_select(
                0,
                timestamp_sample_indices,
            )
        )
        timestamp_tone_audio_samples = torch.zeros(
            timestamp_row_count,
            device=device,
            dtype=torch.bool,
        )
        # A timestamp row follows a sampled tone-only emotion view. Every
        # other timestamp row uses the audio-only tone+speech fallback,
        # including sampled tone+speech and unsampled emotion rows.
        timestamp_tone_speech_samples = ~timestamp_tone_only_samples

        forward_tone_only_samples = torch.cat(
            (
                timestamp_tone_only_samples,
                tone_only_masked_samples.index_select(
                    0,
                    extra_emotion_sample_indices,
                ),
            ),
            dim=0,
        )
        forward_tone_audio_samples = torch.cat(
            (
                timestamp_tone_audio_samples,
                tone_audio_masked_samples.index_select(
                    0,
                    extra_emotion_sample_indices,
                ),
            ),
            dim=0,
        )
        forward_tone_speech_samples = torch.cat(
            (
                timestamp_tone_speech_samples,
                tone_speech_masked_samples.index_select(
                    0,
                    extra_emotion_sample_indices,
                ),
            ),
            dim=0,
        )
        forward_category_count = (
            forward_tone_only_samples.to(dtype=torch.int8)
            + forward_tone_audio_samples.to(dtype=torch.int8)
            + forward_tone_speech_samples.to(dtype=torch.int8)
        )
        if (forward_category_count != 1).any():
            raise ValueError(
                "Every alternate-forward row must select exactly one "
                "modality-masking regime."
            )

        row_lookup = torch.full(
            (batch_size,),
            -1,
            device=device,
            dtype=torch.long,
        )
        if timestamp_row_count > 0:
            row_lookup[timestamp_sample_indices] = torch.arange(
                timestamp_row_count,
                device=device,
                dtype=torch.long,
            )
        if extra_emotion_row_count > 0:
            row_lookup[extra_emotion_sample_indices] = torch.arange(
                timestamp_row_count,
                timestamp_row_count + extra_emotion_row_count,
                device=device,
                dtype=torch.long,
            )
        emotion_forward_rows = row_lookup.index_select(
            0,
            emotion_sample_indices,
        )
        if (emotion_forward_rows < 0).any():
            raise ValueError(
                "An emotion-masked sample has no alternate-forward row."
            )

        return {
            "forward_sample_indices": forward_sample_indices,
            "forward_tone_only_samples": forward_tone_only_samples,
            "forward_tone_audio_samples": forward_tone_audio_samples,
            "forward_tone_speech_samples": forward_tone_speech_samples,
            "timestamp_sample_indices": timestamp_sample_indices,
            "emotion_sample_indices": emotion_sample_indices,
            "emotion_forward_rows": emotion_forward_rows,
        }

    @staticmethod
    def _model_for_masked_forward(model):
        """Avoid starting a second DDP forward bookkeeping cycle.

        The unwrapped DDP module shares exactly the same parameters, autocast
        context, and gradient graph. The ordinary wrapped forward still defines
        DDP's used-parameter set for this iteration.
        """
        if isinstance(
            model,
            torch.nn.parallel.DistributedDataParallel,
        ):
            return model.module
        return model

    @staticmethod
    def _slice_batch_inputs(inputs, selected_indices):
        """Select batch rows for the alternate modality-masked forward.

        Qwen2-Audio receives one audio item per training sample in this
        pipeline, so every tensor whose leading dimension equals the text
        batch size is batch-aligned and must be sliced with the selected rows.
        Each sample appears at most once; a timestamp row reuses its selected
        emotion view when available. Non-tensor metadata and tensors without
        a batch-leading dimension are passed through unchanged.
        """
        input_ids = inputs.get("input_ids")
        if input_ids is None or input_ids.dim() < 1:
            raise ValueError(
                "Modality masking requires batch-aligned input_ids."
            )
        if selected_indices.dim() != 1 or selected_indices.numel() == 0:
            raise ValueError(
                "selected_indices must contain at least one batch row."
            )

        batch_size = int(input_ids.size(0))
        if (
            (selected_indices < 0).any()
            or (selected_indices >= batch_size).any()
        ):
            raise ValueError("A selected modality-mask row is out of range.")

        sliced_inputs = {}
        for name, value in inputs.items():
            if name == "position_ids" and torch.is_tensor(value) and value.ndim == 3:
                sliced_inputs[name] = value.index_select(1, selected_indices.to(value.device))
            elif (
                torch.is_tensor(value)
                and value.dim() > 0
                and int(value.size(0)) == batch_size
            ):
                sliced_inputs[name] = value.index_select(
                    0,
                    selected_indices.to(device=value.device),
                )
            else:
                sliced_inputs[name] = value
        return sliced_inputs

    @staticmethod
    def _build_modality_masked_inputs(
        inputs,
        audio_source_mask,
        speech_source_mask,
        tone_source_mask,
        tone_only_selected_samples,
        tone_audio_selected_samples,
        tone_speech_selected_samples,
    ):
        attention_mask = inputs.get("attention_mask")
        if attention_mask is None:
            raise ValueError(
                "Modality masking requires a two-dimensional attention_mask."
            )
        if attention_mask.dim() != 2:
            raise ValueError(
                "Modality masking expected a two-dimensional attention_mask, "
                f"got shape {tuple(attention_mask.shape)}."
            )
        if tuple(tone_source_mask.shape) != tuple(attention_mask.shape):
            raise ValueError(
                "Tone source mask does not align with attention_mask: "
                f"{tuple(tone_source_mask.shape)} != "
                f"{tuple(attention_mask.shape)}."
            )
        batch_size = int(attention_mask.size(0))
        for name, sample_mask in (
            ("tone_only_selected_samples", tone_only_selected_samples),
            ("tone_audio_selected_samples", tone_audio_selected_samples),
            ("tone_speech_selected_samples", tone_speech_selected_samples),
        ):
            if (
                sample_mask is None
                or sample_mask.dim() != 1
                or sample_mask.numel() != batch_size
            ):
                raise ValueError(f"{name} must have one value per sample.")
        selected_per_sample = (
            tone_only_selected_samples.bool().to(dtype=torch.int8)
            + tone_audio_selected_samples.bool().to(dtype=torch.int8)
            + tone_speech_selected_samples.bool().to(dtype=torch.int8)
        )
        if (selected_per_sample > 1).any():
            raise ValueError("Modality masking regimes must be disjoint.")
        if tone_audio_selected_samples.bool().any():
            raise ValueError(
                "Audio-hidden modality masking is disabled; "
                "tone_audio_selected_samples must be false."
            )
        for name, source_mask in (
            ("Audio", audio_source_mask),
            ("Speech", speech_source_mask),
        ):
            if source_mask is None:
                raise ValueError(
                    f"{name} source mask is required for modality masking."
                )
            if tuple(source_mask.shape) != tuple(attention_mask.shape):
                raise ValueError(
                    f"{name} source mask does not align with attention_mask: "
                    f"{tuple(source_mask.shape)} != "
                    f"{tuple(attention_mask.shape)}."
                )

        masked_attention = attention_mask.clone()
        any_masked_samples = (
            tone_only_selected_samples.bool()
            | tone_audio_selected_samples.bool()
            | tone_speech_selected_samples.bool()
        )
        tone_positions_to_hide = (
            tone_source_mask.bool()
            & any_masked_samples.unsqueeze(-1)
        )
        speech_positions_to_hide = (
            speech_source_mask.bool()
            & tone_speech_selected_samples.bool().unsqueeze(-1)
        )
        positions_to_hide = (
            tone_positions_to_hide
            | speech_positions_to_hide
        )
        masked_attention[positions_to_hide] = 0

        masked_inputs = dict(inputs)
        masked_inputs["attention_mask"] = masked_attention
        return masked_inputs

    def _should_probe_emotion_attention(self, model, emotion_label_mask):
        if not self.log_emotion_source_attention:
            return False
        if not model.training:
            return False
        if emotion_label_mask is None or not emotion_label_mask.any():
            return False

        # compute_loss runs before the optimizer update, so global_step + 1 is
        # the step whose normal Trainer log will consume this diagnostic.
        target_step = int(getattr(self.state, "global_step", 0)) + 1
        if target_step % self.emotion_attention_log_every_n_steps != 0:
            return False
        if target_step == self._last_attention_probe_step:
            return False

        # With gradient accumulation, probe only the first microbatch that maps
        # to this optimizer step.
        self._last_attention_probe_step = target_step
        return True

    def _warn_attention_probe_once(self, message):
        self.log_emotion_source_attention = False
        if self._attention_probe_warning_printed:
            return
        self._attention_probe_warning_printed = True
        if self.is_world_process_zero():
            print(f"[WARN] Emotion attention logging disabled: {message}")

    def _find_attention_probe_modules(self, model):
        if self._attention_probe_modules is not None:
            return self._attention_probe_modules

        named_modules = list(model.named_modules())
        decoder_attention = []
        for name, module in named_modules:
            if not name.endswith("self_attn"):
                continue
            if not is_language_module(name):
                continue
            if not hasattr(module, "q_proj") or not hasattr(module, "k_proj"):
                continue

            layer_match = re.search(r"\.layers\.(\d+)\.self_attn$", name)
            if layer_match is None:
                continue
            decoder_attention.append(
                (int(layer_match.group(1)), name, module)
            )

        if not decoder_attention:
            self._warn_attention_probe_once(
                "could not find language-model decoder self-attention modules"
            )
            return None

        _, attention_name, attention_module = max(
            decoder_attention,
            key=lambda item: item[0],
        )

        rotary_module = getattr(attention_module, "rotary_emb", None)
        if not isinstance(rotary_module, torch.nn.Module):
            decoder_prefix = attention_name.split(".layers.", 1)[0]
            rotary_candidates = [
                (name, module)
                for name, module in named_modules
                if name.startswith(decoder_prefix)
                and name.endswith("rotary_emb")
                and isinstance(module, torch.nn.Module)
            ]
            rotary_module = (
                min(rotary_candidates, key=lambda item: len(item[0]))[1]
                if rotary_candidates
                else None
            )

        self._attention_probe_modules = (
            attention_name,
            attention_module,
            rotary_module,
        )
        return self._attention_probe_modules

    @staticmethod
    def _capture_first_tensor(output):
        if torch.is_tensor(output):
            return output.detach()
        if isinstance(output, (tuple, list)):
            for value in output:
                if torch.is_tensor(value):
                    return value.detach()
        return None

    def _register_attention_probe_hooks(self, model):
        modules = self._find_attention_probe_modules(model)
        if modules is None:
            return None, []

        _, attention_module, rotary_module = modules
        captured = {"attention_module": attention_module}
        handles = []

        def capture_query(module, args, output):
            captured["query_projection"] = self._capture_first_tensor(output)

        def capture_key(module, args, output):
            captured["key_projection"] = self._capture_first_tensor(output)

        def capture_rotary(module, args, output):
            if isinstance(output, (tuple, list)) and len(output) >= 2:
                if torch.is_tensor(output[0]) and torch.is_tensor(output[1]):
                    captured["cos"] = output[0].detach()
                    captured["sin"] = output[1].detach()

        handles.append(
            attention_module.q_proj.register_forward_hook(capture_query)
        )
        handles.append(
            attention_module.k_proj.register_forward_hook(capture_key)
        )
        if rotary_module is not None:
            handles.append(rotary_module.register_forward_hook(capture_rotary))

        # Newer Transformers passes precomputed rotary embeddings into every
        # decoder layer. Capture them directly when that API is available.
        def capture_attention_kwargs(module, args, kwargs):
            decoder_mask = kwargs.get("attention_mask")
            if torch.is_tensor(decoder_mask) and decoder_mask.dim() == 4:
                captured["decoder_attention_mask"] = decoder_mask.detach()
            position_embeddings = kwargs.get("position_embeddings")
            if (
                isinstance(position_embeddings, (tuple, list))
                and len(position_embeddings) >= 2
                and torch.is_tensor(position_embeddings[0])
                and torch.is_tensor(position_embeddings[1])
            ):
                captured["cos"] = position_embeddings[0].detach()
                captured["sin"] = position_embeddings[1].detach()

        try:
            handles.append(
                attention_module.register_forward_pre_hook(
                    capture_attention_kwargs,
                    with_kwargs=True,
                )
            )
        except TypeError:
            # Older PyTorch lacks with_kwargs. The rotary-module hook above
            # remains the compatible path.
            pass

        return captured, handles

    @staticmethod
    def _remove_hooks(handles):
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass

    @staticmethod
    def _rotate_half(hidden_states):
        first_half, second_half = hidden_states.chunk(2, dim=-1)
        return torch.cat((-second_half, first_half), dim=-1)

    @staticmethod
    def _normalize_rotary_tensor(value, batch_size, seq_len, head_dim):
        if value is None or not torch.is_tensor(value):
            return None

        # Qwen2 versions use [batch, seq, dim], [seq, dim], or occasionally
        # [batch, 1, seq, dim].
        if value.dim() == 4 and value.size(1) == 1:
            value = value[:, 0]
        if value.dim() == 2:
            value = value.unsqueeze(0)
        if value.dim() != 3:
            return None
        if value.size(0) == 1 and batch_size > 1:
            value = value.expand(batch_size, -1, -1)
        if (
            value.size(0) != batch_size
            or value.size(1) < seq_len
            or value.size(2) < head_dim
        ):
            return None
        return value[:, :seq_len, :head_dim].unsqueeze(1)

    @torch.no_grad()
    def _emotion_source_attention_stats(
        self,
        captured,
        emotion_label_mask,
        attention_mask,
        source_masks,
    ):
        if not captured:
            return None

        query_projection = captured.get("query_projection")
        key_projection = captured.get("key_projection")
        attention_module = captured.get("attention_module")
        if (
            query_projection is None
            or key_projection is None
            or attention_module is None
            or query_projection.dim() != 3
            or key_projection.dim() != 3
        ):
            self._warn_attention_probe_once(
                "the final decoder query/key projections were not captured"
            )
            return None

        batch_size, seq_len, query_width = query_projection.shape
        key_width = key_projection.size(-1)

        config = getattr(attention_module, "config", None)
        num_heads = int(
            getattr(
                attention_module,
                "num_heads",
                getattr(config, "num_attention_heads", 0),
            )
        )
        num_key_value_heads = int(
            getattr(
                attention_module,
                "num_key_value_heads",
                getattr(config, "num_key_value_heads", 0),
            )
        )
        head_dim = int(
            getattr(
                attention_module,
                "head_dim",
                query_width // num_heads if num_heads > 0 else 0,
            )
        )

        if (
            num_heads <= 0
            or num_key_value_heads <= 0
            or head_dim <= 0
            or query_width != num_heads * head_dim
            or key_width != num_key_value_heads * head_dim
            or num_heads % num_key_value_heads != 0
        ):
            self._warn_attention_probe_once(
                "unsupported decoder attention head dimensions"
            )
            return None

        cos = self._normalize_rotary_tensor(
            text_rotary_tensor(captured.get("cos"), attention_module),
            batch_size=batch_size,
            seq_len=seq_len,
            head_dim=head_dim,
        )
        sin = self._normalize_rotary_tensor(
            text_rotary_tensor(captured.get("sin"), attention_module),
            batch_size=batch_size,
            seq_len=seq_len,
            head_dim=head_dim,
        )
        if cos is None or sin is None:
            self._warn_attention_probe_once(
                "rotary position embeddings were not captured"
            )
            return None

        query_states = query_projection.view(
            batch_size,
            seq_len,
            num_heads,
            head_dim,
        ).transpose(1, 2)
        key_states = key_projection.view(
            batch_size,
            seq_len,
            num_key_value_heads,
            head_dim,
        ).transpose(1, 2)

        query_states = (
            query_states * cos
            + self._rotate_half(query_states) * sin
        )
        key_states = (
            key_states * cos
            + self._rotate_half(key_states) * sin
        )
        if num_key_value_heads != num_heads:
            key_states = key_states.repeat_interleave(
                num_heads // num_key_value_heads,
                dim=1,
            )

        emotion_label_mask = emotion_label_mask.bool()
        if attention_mask is None:
            valid_input = torch.ones(
                batch_size,
                seq_len,
                device=query_states.device,
                dtype=torch.bool,
            )
        else:
            valid_input = attention_mask.bool()

        source_masks = {
            name: mask.bool()
            for name, mask in source_masks.items()
            if mask is not None
        }
        expected_shape = (batch_size, seq_len)
        if (
            tuple(emotion_label_mask.shape) != expected_shape
            or tuple(valid_input.shape) != expected_shape
            or any(
            tuple(mask.shape) != expected_shape
            for mask in source_masks.values()
            )
        ):
            self._warn_attention_probe_once(
                "source masks do not align with decoder token positions"
            )
            return None

        category_sums = {
            name: torch.zeros(
                (),
                device=query_states.device,
                dtype=torch.float32,
            )
            for name in source_masks
        }
        query_count = 0
        span_counts = torch.zeros(
            self.MAX_LOGGED_EMOTION_SPANS, device=query_states.device,
            dtype=torch.float32,
        )
        span_sums = {name: torch.zeros_like(span_counts) for name in source_masks}
        decoder_mask = captured.get("decoder_attention_mask")
        sliding_window = getattr(attention_module, "sliding_window", None)
        key_positions = torch.arange(seq_len, device=query_states.device)
        scaling = float(
            getattr(attention_module, "scaling", head_dim ** -0.5)
        )

        for batch_idx in range(batch_size):
            target_positions = torch.nonzero(
                emotion_label_mask[batch_idx],
                as_tuple=False,
            ).squeeze(-1)
            keys = key_states[batch_idx].float()

            for span_idx, target_position in enumerate(target_positions.tolist()):
                query_position = int(target_position) - 1
                if query_position < 0 or query_position >= seq_len:
                    continue

                valid_keys = (
                    valid_input[batch_idx]
                    & (key_positions <= query_position)
                )
                if sliding_window is not None:
                    valid_keys &= key_positions > query_position - int(sliding_window)
                if not valid_keys.any():
                    continue

                query = query_states[
                    batch_idx,
                    :,
                    query_position,
                    :,
                ].float()
                scores = torch.einsum("hd,hkd->hk", query, keys) * scaling
                if decoder_mask is not None:
                    mask_row = decoder_mask[
                        batch_idx if decoder_mask.size(0) > 1 else 0,
                        :, query_position, :seq_len,
                    ]
                    if mask_row.dtype == torch.bool:
                        scores = scores.masked_fill(~mask_row, float("-inf"))
                    else:
                        scores = scores + mask_row.float()
                scores = scores.masked_fill(
                    ~valid_keys.unsqueeze(0),
                    torch.finfo(scores.dtype).min,
                )
                attention = torch.softmax(scores, dim=-1).mean(dim=0)

                for name, mask in source_masks.items():
                    category_keys = mask[batch_idx] & valid_keys
                    mass = attention[category_keys].sum()
                    category_sums[name] += mass
                    if span_idx < self.MAX_LOGGED_EMOTION_SPANS:
                        span_sums[name][span_idx] += mass
                query_count += 1
                if span_idx < self.MAX_LOGGED_EMOTION_SPANS:
                    span_counts[span_idx] += 1

        if query_count == 0:
            return None

        return {
            "category_sums": category_sums,
            "query_count": query_count,
            "span_sums": span_sums,
            "span_counts": span_counts,
        }

    @staticmethod
    def _masked_ce_loss_from_logits(
        shift_logits,
        shift_labels,
        shifted_mask,
        token_weights=None,
    ):
        if shifted_mask is None:
            return WeightedSFTTrainer._zero_like_loss(shift_logits), 0, 0

        shifted_mask = shifted_mask.bool() & (shift_labels != -100)
        num_tokens = int(shifted_mask.sum().detach().cpu().item())
        sample_has_target = shifted_mask.any(dim=-1)
        num_samples = int(sample_has_target.sum().detach().cpu().item())

        if num_tokens == 0:
            return WeightedSFTTrainer._zero_like_loss(shift_logits), 0, 0

        per_token_ce = F.cross_entropy(
            shift_logits[shifted_mask],
            shift_labels[shifted_mask],
            reduction="none",
        )
        if token_weights is not None:
            token_weights = token_weights.to(
                device=per_token_ce.device,
                dtype=per_token_ce.dtype,
            )
            if token_weights.numel() != num_tokens:
                raise ValueError(
                    "Timestamp coefficient count does not match its auxiliary "
                    f"mask: {token_weights.numel()} != {num_tokens}."
                )
            per_token_ce = per_token_ce * token_weights

        # Sum span losses per sample, then average across samples so longer targets
        # contribute more terms while keeping batch-size normalization.
        sample_indices = torch.nonzero(
            shifted_mask,
            as_tuple=False,
        )[:, 0]
        per_sample_sum = torch.zeros(
            int(shift_labels.size(0)),
            device=per_token_ce.device,
            dtype=per_token_ce.dtype,
        ).scatter_add(
            0,
            sample_indices,
            per_token_ce,
        )
        loss = per_sample_sum[sample_has_target].mean()
        return loss, num_tokens, num_samples

    @staticmethod
    def _restricted_emotion_ce_loss(
        shift_logits,
        shift_labels,
        shifted_mask,
        emotion_token_ids,
        max_logged_spans=4,
        alternate_shift_logits=None,
        alternate_sample_mask=None,
        alternate_sample_indices=None,
        alternate_forward_rows=None,
        tone_masked_sample_mask=None,
        tone_audio_masked_sample_mask=None,
        tone_speech_masked_sample_mask=None,
    ):
        batch_size = int(shift_labels.size(0))
        empty_position_stats = {
            "ce_sums": torch.zeros(
                max_logged_spans,
                device=shift_logits.device,
                dtype=torch.float32,
            ),
            "sample_count": torch.tensor(
                float(batch_size),
                device=shift_logits.device,
                dtype=torch.float32,
            ),
            "tone_visible_ce_sum": torch.zeros(
                (),
                device=shift_logits.device,
                dtype=torch.float32,
            ),
            "tone_masked_ce_sum": torch.zeros(
                (),
                device=shift_logits.device,
                dtype=torch.float32,
            ),
            "tone_masked_tokens": torch.zeros(
                (),
                device=shift_logits.device,
                dtype=torch.float32,
            ),
            "tone_audio_visible_ce_sum": torch.zeros(
                (),
                device=shift_logits.device,
                dtype=torch.float32,
            ),
            "tone_audio_masked_ce_sum": torch.zeros(
                (),
                device=shift_logits.device,
                dtype=torch.float32,
            ),
            "tone_audio_masked_tokens": torch.zeros(
                (),
                device=shift_logits.device,
                dtype=torch.float32,
            ),
            "tone_speech_visible_ce_sum": torch.zeros(
                (),
                device=shift_logits.device,
                dtype=torch.float32,
            ),
            "tone_speech_masked_ce_sum": torch.zeros(
                (),
                device=shift_logits.device,
                dtype=torch.float32,
            ),
            "tone_speech_masked_tokens": torch.zeros(
                (),
                device=shift_logits.device,
                dtype=torch.float32,
            ),
            "modality_masked_tokens": torch.zeros(
                (),
                device=shift_logits.device,
                dtype=torch.float32,
            ),
        }

        if shifted_mask is None:
            return (
                WeightedSFTTrainer._zero_like_loss(shift_logits),
                0,
                0,
                empty_position_stats,
            )

        shifted_mask = shifted_mask.bool() & (shift_labels != -100)
        num_tokens = int(shifted_mask.sum().detach().cpu().item())
        sample_has_target = shifted_mask.any(dim=-1)
        num_samples = int(sample_has_target.sum().detach().cpu().item())

        if num_tokens == 0:
            return (
                WeightedSFTTrainer._zero_like_loss(shift_logits),
                0,
                0,
                empty_position_stats,
            )

        candidate_token_ids = torch.tensor(
            emotion_token_ids,
            device=shift_logits.device,
            dtype=torch.long,
        )
        if (
            (candidate_token_ids < 0).any()
            or (candidate_token_ids >= shift_logits.size(-1)).any()
        ):
            raise ValueError(
                "An emotion candidate token ID is outside the model vocabulary."
            )

        # Restrict the softmax denominator to the first tokens of the valid
        # emotion labels. Full-vocabulary validity is still trained by SFT.
        visible_emotion_logits = shift_logits[shifted_mask].index_select(
            dim=-1,
            index=candidate_token_ids,
        )
        emotion_logits = visible_emotion_logits
        masked_token_selector = torch.zeros(
            num_tokens,
            device=shift_logits.device,
            dtype=torch.bool,
        )

        token_coordinates = torch.nonzero(
            shifted_mask,
            as_tuple=False,
        )
        sample_indices = token_coordinates[:, 0]
        token_positions = token_coordinates[:, 1]

        if alternate_shift_logits is not None:
            if (
                alternate_sample_mask is None
                or alternate_sample_indices is None
                or alternate_forward_rows is None
            ):
                raise ValueError(
                    "alternate_sample_mask, alternate_sample_indices, and "
                    "alternate_forward_rows are required with "
                    "alternate_shift_logits."
                )
            if (
                alternate_shift_logits.dim() != shift_logits.dim()
                or tuple(alternate_shift_logits.shape[1:])
                != tuple(shift_logits.shape[1:])
            ):
                raise ValueError(
                    "Selected modality-masked logits do not align with the "
                    "normal sequence/vocabulary dimensions: "
                    f"{tuple(alternate_shift_logits.shape[1:])} != "
                    f"{tuple(shift_logits.shape[1:])}."
                )
            if (
                alternate_sample_mask.dim() != 1
                or alternate_sample_mask.numel() != batch_size
            ):
                raise ValueError(
                    "alternate_sample_mask must have one value per sample."
                )

            alternate_sample_indices = alternate_sample_indices.to(
                device=shift_logits.device,
                dtype=torch.long,
            )
            alternate_forward_rows = alternate_forward_rows.to(
                device=shift_logits.device,
                dtype=torch.long,
            )
            if (
                alternate_sample_indices.dim() != 1
                or alternate_sample_indices.numel()
                != alternate_forward_rows.numel()
            ):
                raise ValueError(
                    "alternate_sample_indices and alternate_forward_rows must "
                    "provide one row mapping per selected emotion sample."
                )
            if (
                (alternate_sample_indices < 0).any()
                or (alternate_sample_indices >= batch_size).any()
                or torch.unique(alternate_sample_indices).numel()
                != alternate_sample_indices.numel()
            ):
                raise ValueError(
                    "alternate_sample_indices contains an invalid or "
                    "duplicate normal-batch row."
                )
            if (
                alternate_forward_rows.dim() != 1
                or (alternate_forward_rows < 0).any()
                or (
                    alternate_forward_rows
                    >= alternate_shift_logits.size(0)
                ).any()
                or torch.unique(alternate_forward_rows).numel()
                != alternate_forward_rows.numel()
            ):
                raise ValueError(
                    "alternate_forward_rows contains an invalid or duplicate "
                    "masked-forward row."
                )

            expected_alternate_mask = torch.zeros(
                batch_size,
                device=shift_logits.device,
                dtype=torch.bool,
            )
            expected_alternate_mask[alternate_sample_indices] = True
            if not torch.equal(
                expected_alternate_mask,
                alternate_sample_mask.to(
                    device=shift_logits.device,
                    dtype=torch.bool,
                ),
            ):
                raise ValueError(
                    "alternate_sample_indices and alternate_sample_mask "
                    "select different normal-batch rows."
                )

            masked_token_selector = alternate_sample_mask.bool()[
                sample_indices
            ]
            if masked_token_selector.any():
                normal_to_alternate = torch.full(
                    (batch_size,),
                    -1,
                    device=shift_logits.device,
                    dtype=torch.long,
                )
                normal_to_alternate[alternate_sample_indices] = (
                    alternate_forward_rows
                )
                alternate_rows = normal_to_alternate[
                    sample_indices[masked_token_selector]
                ]
                if (alternate_rows < 0).any():
                    raise ValueError(
                        "An alternate emotion target has no selected masked "
                        "forward row."
                    )
                alternate_emotion_logits = alternate_shift_logits[
                    alternate_rows,
                    token_positions[masked_token_selector],
                ].index_select(
                    dim=-1,
                    index=candidate_token_ids,
                )
                emotion_logits = visible_emotion_logits.clone()
                emotion_logits[masked_token_selector] = (
                    alternate_emotion_logits
                )

        gold_token_ids = shift_labels[shifted_mask]
        gold_candidate_matches = (
            gold_token_ids.unsqueeze(-1) == candidate_token_ids.unsqueeze(0)
        )

        if (gold_candidate_matches.sum(dim=-1) != 1).any():
            invalid_ids = torch.unique(
                gold_token_ids[gold_candidate_matches.sum(dim=-1) != 1]
            ).tolist()
            raise ValueError(
                "Emotion auxiliary mask points to labels outside the restricted "
                f"emotion candidate set: {invalid_ids}."
            )

        gold_candidate_indices = gold_candidate_matches.to(torch.long).argmax(
            dim=-1
        )
        per_token_ce = F.cross_entropy(
            emotion_logits,
            gold_candidate_indices,
            reduction="none",
        )

        def sample_mask_to_token_selector(sample_mask, name):
            if sample_mask is None:
                return torch.zeros_like(masked_token_selector)
            if sample_mask.dim() != 1 or sample_mask.numel() != batch_size:
                raise ValueError(f"{name} must have one value per sample.")
            return sample_mask.bool()[sample_indices]

        # If callers use the older single-category interface, preserve its
        # diagnostics by treating all alternate examples as tone-masked.
        if (
            tone_masked_sample_mask is None
            and tone_audio_masked_sample_mask is None
            and tone_speech_masked_sample_mask is None
        ):
            tone_token_selector = masked_token_selector
            tone_audio_token_selector = torch.zeros_like(
                masked_token_selector
            )
            tone_speech_token_selector = torch.zeros_like(
                masked_token_selector
            )
        else:
            tone_token_selector = sample_mask_to_token_selector(
                tone_masked_sample_mask,
                "tone_masked_sample_mask",
            )
            tone_audio_token_selector = sample_mask_to_token_selector(
                tone_audio_masked_sample_mask,
                "tone_audio_masked_sample_mask",
            )
            tone_speech_token_selector = sample_mask_to_token_selector(
                tone_speech_masked_sample_mask,
                "tone_speech_masked_sample_mask",
            )

        category_count = (
            tone_token_selector.to(dtype=torch.int8)
            + tone_audio_token_selector.to(dtype=torch.int8)
            + tone_speech_token_selector.to(dtype=torch.int8)
        )
        if (category_count > 1).any():
            raise ValueError("Emotion masking categories must be disjoint.")
        if not torch.equal(
            tone_token_selector
            | tone_audio_token_selector
            | tone_speech_token_selector,
            masked_token_selector,
        ):
            raise ValueError(
                "Emotion masking category masks do not match the alternate "
                "sample mask."
            )

        def category_ce_stats(token_selector):
            if not token_selector.any():
                zero = torch.zeros(
                    (),
                    device=shift_logits.device,
                    dtype=torch.float32,
                )
                return zero, zero.clone(), zero.clone()

            visible_selected_ce = F.cross_entropy(
                visible_emotion_logits[token_selector],
                gold_candidate_indices[token_selector],
                reduction="none",
            )
            return (
                visible_selected_ce.detach().float().sum(),
                per_token_ce[token_selector].detach().float().sum(),
                token_selector.sum().to(dtype=torch.float32),
            )

        (
            tone_visible_ce_sum,
            tone_masked_ce_sum,
            tone_masked_tokens,
        ) = category_ce_stats(tone_token_selector)
        (
            tone_audio_visible_ce_sum,
            tone_audio_masked_ce_sum,
            tone_audio_masked_tokens,
        ) = category_ce_stats(tone_audio_token_selector)
        (
            tone_speech_visible_ce_sum,
            tone_speech_masked_ce_sum,
            tone_speech_masked_tokens,
        ) = category_ce_stats(tone_speech_token_selector)
        modality_masked_tokens = masked_token_selector.sum().to(
            dtype=torch.float32
        )

        # Scatter row-major token losses back to their samples, sum across spans,
        # then average over samples with an emotion target.
        per_sample_sum = torch.zeros(
            batch_size,
            device=per_token_ce.device,
            dtype=per_token_ce.dtype,
        ).scatter_add(
            0,
            sample_indices,
            per_token_ce,
        )
        loss = per_sample_sum[sample_has_target].mean()

        # Indices 0-3 refer to the first through fourth emotion markers.
        # Missing positions contribute zero to the per-position log.
        token_ordinals = (
            shifted_mask.to(dtype=torch.long).cumsum(dim=-1)[shifted_mask]
            - 1
        )
        detached_ce = per_token_ce.detach().float()
        position_ce_sums = torch.zeros(
            max_logged_spans,
            device=shift_logits.device,
            dtype=torch.float32,
        )

        for position_idx in range(max_logged_spans):
            at_position = token_ordinals == position_idx
            position_ce_sums[position_idx] = detached_ce[
                at_position
            ].sum()

        position_stats = {
            "ce_sums": position_ce_sums,
            "sample_count": empty_position_stats["sample_count"],
            "tone_visible_ce_sum": tone_visible_ce_sum,
            "tone_masked_ce_sum": tone_masked_ce_sum,
            "tone_masked_tokens": tone_masked_tokens,
            "tone_audio_visible_ce_sum": tone_audio_visible_ce_sum,
            "tone_audio_masked_ce_sum": tone_audio_masked_ce_sum,
            "tone_audio_masked_tokens": tone_audio_masked_tokens,
            "tone_speech_visible_ce_sum": tone_speech_visible_ce_sum,
            "tone_speech_masked_ce_sum": tone_speech_masked_ce_sum,
            "tone_speech_masked_tokens": tone_speech_masked_tokens,
            "modality_masked_tokens": modality_masked_tokens,
        }

        return loss, num_tokens, num_samples, position_stats

    def _accumulate_diagnostic_tensor(self, key, value):
        if value is None:
            return

        detached = value.detach().to(dtype=torch.float64)
        existing = self._training_diagnostic_sums.get(key)
        if existing is None:
            self._training_diagnostic_sums[key] = detached.clone()
            return

        if existing.shape != detached.shape:
            raise ValueError(
                f"Diagnostic accumulator shape changed for {key!r}: "
                f"{tuple(existing.shape)} != {tuple(detached.shape)}."
            )
        existing.add_(detached.to(device=existing.device))

    def _accumulate_diagnostic_count(self, key, count, reference):
        self._accumulate_diagnostic_tensor(
            key,
            torch.as_tensor(
                float(count),
                device=reference.device,
                dtype=torch.float64,
            ),
        )

    def _accumulate_diagnostic_mean(self, key, mean_value, count):
        if mean_value is None or count <= 0:
            return

        count_tensor = torch.as_tensor(
            float(count),
            device=mean_value.device,
            dtype=torch.float64,
        )
        self._accumulate_diagnostic_tensor(
            f"{key}_sum",
            mean_value.detach().to(dtype=torch.float64) * count_tensor,
        )
        self._accumulate_diagnostic_tensor(f"{key}_count", count_tensor)

    def _consume_training_diagnostics(self):
        if not self._training_diagnostic_sums:
            return {}

        sums = self._training_diagnostic_sums

        def scalar(key, default=0.0):
            value = sums.get(key)
            if value is None:
                return float(default)
            return float(value.detach().cpu().item())

        def vector(key, length):
            value = sums.get(key)
            if value is None:
                return torch.zeros(length, dtype=torch.float64)
            return value.detach().cpu().to(dtype=torch.float64)

        def accumulated_mean(key, default=0.0):
            count = scalar(f"{key}_count")
            if count <= 0.0:
                return float(default)
            return scalar(f"{key}_sum") / count

        # Log objective losses, emotion loss by position, and source attention.
        # Trainer already logs total loss, gradient norm, LR, step, and epoch.
        logs = {
            "train/sft_ce": accumulated_mean("sft_ce"),
            "train/active_sft_loss_weight": accumulated_mean(
                "active_sft_loss_weight"
            ),
            "train/active_start_timestamp_loss_weight": accumulated_mean(
                "active_start_timestamp_loss_weight"
            ),
            "train/active_end_timestamp_loss_weight": accumulated_mean(
                "active_end_timestamp_loss_weight"
            ),
            "train/active_emotion_loss_weight": accumulated_mean(
                "active_emotion_loss_weight"
            ),
            "train/start_timestamp_ce": accumulated_mean(
                "start_timestamp_aux"
            ),
            "train/end_timestamp_ce": accumulated_mean(
                "end_timestamp_aux"
            ),
            "train/emotion_ce": accumulated_mean("emotion_aux"),
            "train/emotion_ce_per_span": (
                scalar("emotion_aux_sum") / scalar("emotion_tokens")
                if scalar("emotion_tokens") > 0.0
                else 0.0
            ),
        }

        if scalar("start_timestamp_distance_coefficient_count") > 0.0:
            logs["train/start_timestamp_distance_coefficient"] = accumulated_mean(
                "start_timestamp_distance_coefficient"
            )
        if scalar("end_timestamp_distance_coefficient_count") > 0.0:
            logs["train/end_timestamp_distance_coefficient"] = accumulated_mean(
                "end_timestamp_distance_coefficient"
            )

        position_ce_sums = vector(
            "emotion_position_ce_sums",
            self.MAX_LOGGED_EMOTION_SPANS,
        )
        position_sample_count = scalar("emotion_position_sample_count")

        for position_idx in range(self.MAX_LOGGED_EMOTION_SPANS):
            ce_sum = float(position_ce_sums[position_idx].item())
            prefix = f"train/emotion_span_{position_idx + 1}"

            # Sum CE at this position and divide by all sampled examples,
            # including those with no emotion marker at this position.
            logs[f"{prefix}_ce"] = (
                ce_sum / position_sample_count
                if position_sample_count > 0.0
                else 0.0
            )

        for view in ("", "masked_"):
            prefix = f"emotion_attention_{view}"
            count = scalar(f"{prefix}query_count")
            if count <= 0.0:
                continue
            logs[f"train/{prefix}query_count"] = count
            span_counts = vector(f"{prefix}span_counts", self.MAX_LOGGED_EMOTION_SPANS)
            for category in ("audio", "speech", "tone"):
                logs[f"train/{prefix}{category}_mass"] = (
                    scalar(f"{prefix}{category}_sum") / count
                )
                span_sums = vector(
                    f"{prefix}{category}_span_sums", self.MAX_LOGGED_EMOTION_SPANS
                )
                for i in range(self.MAX_LOGGED_EMOTION_SPANS):
                    # Missing spans are absent, not zero-valued observations.
                    if span_counts[i] > 0:
                        logs[f"train/{prefix}span_{i + 1}_{category}_mass"] = (
                            float(span_sums[i] / span_counts[i])
                        )
            for i in range(self.MAX_LOGGED_EMOTION_SPANS):
                if span_counts[i] > 0:
                    logs[f"train/{prefix}span_{i + 1}_query_count"] = float(span_counts[i])

        modality_mask_eligible = scalar(
            "modality_mask_eligible_samples"
        )
        modality_mask_selected = scalar(
            "modality_mask_selected_samples"
        )
        if modality_mask_eligible > 0.0:
            logs["train/modality_mask_fraction"] = (
                modality_mask_selected / modality_mask_eligible
            )
        if modality_mask_selected > 0.0:
            for category in ("tone_only", "tone_audio", "tone_speech"):
                logs[f"train/modality_mask_{category}_fraction"] = (
                    scalar(f"modality_mask_{category}_selected_samples")
                    / modality_mask_selected
                )

        tone_masked_emotion_tokens = scalar(
            "tone_masked_emotion_tokens"
        )
        if tone_masked_emotion_tokens > 0.0:
            logs["train/emotion_ce_tone_visible"] = (
                scalar("tone_visible_emotion_ce_sum")
                / tone_masked_emotion_tokens
            )
            logs["train/emotion_ce_tone_masked"] = (
                scalar("tone_masked_emotion_ce_sum")
                / tone_masked_emotion_tokens
            )

        tone_audio_masked_emotion_tokens = scalar(
            "tone_audio_masked_emotion_tokens"
        )
        if tone_audio_masked_emotion_tokens > 0.0:
            logs["train/emotion_ce_tone_audio_visible"] = (
                scalar("tone_audio_visible_emotion_ce_sum")
                / tone_audio_masked_emotion_tokens
            )
            logs["train/emotion_ce_tone_audio_masked"] = (
                scalar("tone_audio_masked_emotion_ce_sum")
                / tone_audio_masked_emotion_tokens
            )

        tone_speech_masked_emotion_tokens = scalar(
            "tone_speech_masked_emotion_tokens"
        )
        if tone_speech_masked_emotion_tokens > 0.0:
            logs["train/emotion_ce_tone_speech_visible"] = (
                scalar("tone_speech_visible_emotion_ce_sum")
                / tone_speech_masked_emotion_tokens
            )
            logs["train/emotion_ce_tone_speech_masked"] = (
                scalar("tone_speech_masked_emotion_ce_sum")
                / tone_speech_masked_emotion_tokens
            )

        self._training_diagnostic_sums = {}
        return logs

    def log(self, logs, *args, **kwargs):
        """Attach window-aggregated diagnostics to normal Trainer logs."""
        logs = dict(logs)
        is_normal_training_log = (
            getattr(self, "is_in_train", False)
            and any(
                key in logs
                for key in ("loss", "grad_norm", "learning_rate")
            )
        )

        if is_normal_training_log and self._training_diagnostic_sums:
            logs.update(self._consume_training_diagnostics())

        return super().log(logs, *args, **kwargs)

    def _timestamp_distance_coefficients(
        self,
        shift_logits,
        shift_labels,
        shifted_mask,
    ):
        if shifted_mask is None:
            return None, 0, None, None

        if not self.timestamp_token_ids_for_distance:
            return None, 0, None, None

        shifted_mask = (
            shifted_mask.bool()
            & (shift_labels != -100)
        )
        num_tokens = int(shifted_mask.sum().detach().cpu().item())

        if num_tokens == 0:
            return None, 0, None, None

        with torch.no_grad():
            timestamp_token_ids = torch.tensor(
                self.timestamp_token_ids_for_distance,
                dtype=torch.long,
                device=shift_logits.device,
            )
            timestamp_values = torch.tensor(
                self.timestamp_token_values_for_distance,
                dtype=torch.float32,
                device=shift_logits.device,
            )

            # Use the actual full-vocabulary prediction. Renormalizing over only
            # timestamp logits can make a non-timestamp prediction look correct.
            predicted_token_ids = shift_logits.detach()[shifted_mask].argmax(dim=-1)
            gold_token_ids = shift_labels[shifted_mask]

            predicted_time_lookup = torch.full(
                (shift_logits.size(-1),),
                fill_value=-1.0,
                dtype=torch.float32,
                device=shift_logits.device,
            )
            predicted_time_lookup[timestamp_token_ids] = timestamp_values
            gold_time = predicted_time_lookup[gold_token_ids]
            if (gold_time < 0.0).any():
                invalid_ids = torch.unique(gold_token_ids[gold_time < 0.0]).tolist()
                raise ValueError(
                    "Timestamp auxiliary mask points to non-timestamp label IDs: "
                    f"{invalid_ids}"
                )

            pred_time = predicted_time_lookup[predicted_token_ids]
            predicted_is_timestamp = pred_time >= 0.0
            distance = torch.abs(pred_time - gold_time)

            # For errors up to the pivot, divide by one grid step beyond it so the
            # coefficient stays below 1. Larger errors use distance/pivot and exceed 1.
            near_coeff = distance / (
                self.timestamp_distance_coeff_pivot_sec + TIMESTAMP_STEP
            )
            far_coeff = distance / self.timestamp_distance_coeff_pivot_sec
            coeff = torch.where(
                distance <= self.timestamp_distance_coeff_pivot_sec,
                near_coeff,
                far_coeff,
            )
            coeff = torch.clamp(
                coeff,
                min=self.timestamp_distance_coeff_min,
                max=self.timestamp_distance_coeff_max,
            )

            # Predicting an ordinary vocabulary token at a timestamp target is
            # always treated as the maximum timestamp error.
            coeff = torch.where(
                predicted_is_timestamp,
                coeff,
                torch.full_like(coeff, self.timestamp_distance_coeff_max),
            )

            coeff = torch.nan_to_num(
                coeff,
                nan=self.timestamp_distance_coeff_max,
                posinf=self.timestamp_distance_coeff_max,
                neginf=self.timestamp_distance_coeff_min,
            )

            effective_distance = torch.where(
                predicted_is_timestamp,
                distance,
                torch.full_like(
                    distance,
                    self.timestamp_distance_coeff_pivot_sec
                    * self.timestamp_distance_coeff_max,
                ),
            )
            distance_mean = effective_distance.mean()
            coeff_mean = coeff.mean()

        return coeff, num_tokens, distance_mean, coeff_mean

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = dict(inputs)
        thinker = unwrap_model_for_generation(model)
        if hasattr(thinker, "get_base_model"):
            thinker = thinker.get_base_model()
        if "position_ids" not in inputs and getattr(thinker.config, "model_type", "") == "qwen2_5_omni_thinker":
            feature_mask = inputs.get("feature_attention_mask")
            audio_lengths = (
                feature_mask.sum(dim=-1) if feature_mask is not None else None
            )
            with torch.no_grad():
                positions, _ = thinker.get_rope_index(
                    input_ids=inputs["input_ids"],
                    image_grid_thw=inputs.get("image_grid_thw"),
                    video_grid_thw=inputs.get("video_grid_thw"),
                    attention_mask=inputs.get("attention_mask"),
                    use_audio_in_video=False,
                    audio_seqlens=audio_lengths,
                    second_per_grids=inputs.get("video_second_per_grid"),
                )
            # Reuse the full-view positions in the masked pass. Recomputing
            # them after masking would also shift the remaining text tokens.
            inputs["position_ids"] = positions
        labels = inputs.pop("labels")
        start_timestamp_label_mask = inputs.pop("start_timestamp_label_mask", None)
        end_timestamp_label_mask = inputs.pop("end_timestamp_label_mask", None)
        emotion_label_mask = inputs.pop("emotion_label_mask", None)
        audio_source_mask = inputs.pop("audio_source_mask", None)
        speech_source_mask = inputs.pop("speech_source_mask", None)
        tone_source_mask = inputs.pop("tone_source_mask", None)
        tone_attention_source_mask = inputs.pop("tone_attention_source_mask", None)
        speech_content_available = inputs.pop(
            "speech_content_available",
            None,
        )

        loss_schedule = self._auxiliary_loss_schedule()
        active_start_timestamp_loss_weight = loss_schedule[
            "start_timestamp_weight"
        ]
        active_end_timestamp_loss_weight = loss_schedule[
            "end_timestamp_weight"
        ]
        active_emotion_loss_weight = loss_schedule["emotion_weight"]
        active_sft_loss_weight = (
            self.sft_loss_weight if self.use_sft_loss else 0.0
        )

        (
            tone_only_masked_samples,
            tone_audio_masked_samples,
            tone_speech_masked_samples,
            modality_mask_eligible_samples,
        ) = self._sample_modality_masked_samples(
            model=model,
            emotion_label_mask=emotion_label_mask,
            audio_source_mask=audio_source_mask,
            speech_source_mask=speech_source_mask,
            tone_source_mask=tone_source_mask,
            speech_content_available=speech_content_available,
            emotion_loss_active=active_emotion_loss_weight > 0.0,
        )
        batch_size = int(labels.size(0))
        empty_sample_mask = torch.zeros(
            batch_size,
            device=labels.device,
            dtype=torch.bool,
        )
        if tone_only_masked_samples is None:
            tone_only_masked_samples = empty_sample_mask.clone()
        if tone_audio_masked_samples is None:
            tone_audio_masked_samples = empty_sample_mask.clone()
        if tone_speech_masked_samples is None:
            tone_speech_masked_samples = empty_sample_mask.clone()

        tone_only_masked_sample_count = (
            int(tone_only_masked_samples.sum().detach().cpu().item())
        )
        tone_audio_masked_sample_count = (
            int(tone_audio_masked_samples.sum().detach().cpu().item())
        )
        tone_speech_masked_sample_count = (
            int(tone_speech_masked_samples.sum().detach().cpu().item())
        )
        modality_masked_samples = (
            tone_only_masked_samples
            | tone_audio_masked_samples
            | tone_speech_masked_samples
        )
        modality_masked_sample_count = (
            tone_only_masked_sample_count
            + tone_audio_masked_sample_count
            + tone_speech_masked_sample_count
        )

        timestamp_target_mask = torch.zeros_like(empty_sample_mask)
        for timestamp_label_mask in (
            start_timestamp_label_mask,
            end_timestamp_label_mask,
        ):
            if timestamp_label_mask is not None:
                timestamp_target_mask |= timestamp_label_mask.bool().any(
                    dim=-1
                )
        timestamp_loss_samples = (
            timestamp_target_mask
            if loss_schedule["timestamp_loss_active"]
            else empty_sample_mask
        )
        if timestamp_loss_samples.any():
            if (
                audio_source_mask is None
                or speech_source_mask is None
                or tone_source_mask is None
            ):
                raise ValueError(
                    "Audio-preserving timestamp supervision requires aligned "
                    "audio, speech, and affective-context source masks."
                )
            timestamp_without_audio = (
                timestamp_loss_samples
                & ~audio_source_mask.bool().any(dim=-1)
            )
            if timestamp_without_audio.any():
                invalid_rows = torch.nonzero(
                    timestamp_without_audio,
                    as_tuple=False,
                ).squeeze(-1).tolist()
                raise ValueError(
                    "Audio-preserving timestamp supervision found no audio "
                    "tokens "
                    f"for batch rows {invalid_rows}."
                )

        timestamp_context_available = (
            speech_source_mask.bool().any(dim=-1)
            | tone_source_mask.bool().any(dim=-1)
        )
        timestamp_masked_samples = (
            timestamp_loss_samples & timestamp_context_available
        )
        timestamp_unmasked_samples = (
            timestamp_loss_samples & ~timestamp_context_available
        )

        masked_forward_plan = self._build_masked_forward_plan(
            timestamp_masked_samples=timestamp_masked_samples,
            tone_only_masked_samples=tone_only_masked_samples,
            tone_audio_masked_samples=tone_audio_masked_samples,
            tone_speech_masked_samples=tone_speech_masked_samples,
        )
        masked_forward_sample_indices = masked_forward_plan[
            "forward_sample_indices"
        ]
        masked_forward_sample_count = int(
            masked_forward_sample_indices.numel()
        )
        timestamp_masked_sample_indices = masked_forward_plan[
            "timestamp_sample_indices"
        ]
        timestamp_masked_sample_count = int(
            timestamp_masked_sample_indices.numel()
        )
        timestamp_unmasked_sample_indices = torch.nonzero(
            timestamp_unmasked_samples,
            as_tuple=False,
        ).squeeze(-1)
        timestamp_unmasked_sample_count = int(
            timestamp_unmasked_sample_indices.numel()
        )
        modality_masked_sample_indices = masked_forward_plan[
            "emotion_sample_indices"
        ]

        capture_attention = self._should_probe_emotion_attention(
            model=model,
            emotion_label_mask=emotion_label_mask,
        )
        normal_attention_capture = None
        normal_attention_hook_handles = []
        if capture_attention:
            (
                normal_attention_capture,
                normal_attention_hook_handles,
            ) = (
                self._register_attention_probe_hooks(model)
            )

        try:
            outputs = model(**inputs)
        finally:
            self._remove_hooks(normal_attention_hook_handles)

        logits = outputs.logits

        timestamp_masked_logits = None
        modality_masked_logits = None
        # Measure the same unmasked view for SFT and the full objective.
        # Consume detached projections now to avoid retaining both captures.
        attention_stats = None
        masked_attention_stats = None
        if normal_attention_capture:
            normal_mask = getattr(outputs, "attention_mask", None)
            if normal_mask is None:
                normal_mask = inputs.get("attention_mask")
            attention_stats = self._emotion_source_attention_stats(
                captured=normal_attention_capture,
                emotion_label_mask=emotion_label_mask,
                attention_mask=normal_mask,
                source_masks={
                    "audio": audio_source_mask,
                    "speech": speech_source_mask,
                    "tone": tone_attention_source_mask,
                },
            )
            normal_attention_capture.clear()

        if masked_forward_sample_count > 0:
            selected_inputs = self._slice_batch_inputs(
                inputs=inputs,
                selected_indices=masked_forward_sample_indices,
            )
            selected_audio_source_mask = audio_source_mask.index_select(
                0,
                masked_forward_sample_indices,
            )
            selected_speech_source_mask = speech_source_mask.index_select(
                0,
                masked_forward_sample_indices,
            )
            selected_tone_source_mask = tone_source_mask.index_select(
                0,
                masked_forward_sample_indices,
            )
            modality_masked_inputs = self._build_modality_masked_inputs(
                inputs=selected_inputs,
                audio_source_mask=selected_audio_source_mask,
                speech_source_mask=selected_speech_source_mask,
                tone_source_mask=selected_tone_source_mask,
                tone_only_selected_samples=masked_forward_plan[
                    "forward_tone_only_samples"
                ],
                tone_audio_selected_samples=masked_forward_plan[
                    "forward_tone_audio_samples"
                ],
                tone_speech_selected_samples=masked_forward_plan[
                    "forward_tone_speech_samples"
                ],
            )
            masked_attention_capture = None
            masked_attention_hook_handles = []
            masked_forward_model = self._model_for_masked_forward(model)
            if capture_attention and modality_masked_sample_count > 0:
                (
                    masked_attention_capture,
                    masked_attention_hook_handles,
                ) = self._register_attention_probe_hooks(
                    masked_forward_model
                )

            try:
                modality_masked_outputs = masked_forward_model(
                    **modality_masked_inputs
                )
            finally:
                self._remove_hooks(masked_attention_hook_handles)

            all_masked_logits = modality_masked_outputs.logits
            if timestamp_masked_sample_count > 0:
                # Timestamp rows are deliberately first in the alternate
                # batch, so this is a storage-sharing view rather than a
                # full-vocabulary index_select copy.
                timestamp_masked_logits = all_masked_logits.narrow(
                    0,
                    0,
                    timestamp_masked_sample_count,
                )
            if modality_masked_sample_count > 0:
                # Reuse the combined logits and map emotion targets to rows below
                # to avoid copying the large logits tensor again.
                modality_masked_logits = all_masked_logits

            requested_masked_attention = modality_masked_inputs.get(
                "attention_mask"
            )
            returned_masked_attention = getattr(
                modality_masked_outputs,
                "attention_mask",
                None,
            )
            if returned_masked_attention is not None:
                if tuple(returned_masked_attention.shape) != tuple(
                    requested_masked_attention.shape
                ):
                    raise ValueError(
                        "Qwen2-Audio changed the modality-masked attention "
                        "shape during the forward pass: "
                        f"{tuple(requested_masked_attention.shape)} -> "
                        f"{tuple(returned_masked_attention.shape)}."
                    )
                newly_hidden_positions = (
                    selected_inputs["attention_mask"].bool()
                    & ~requested_masked_attention.bool()
                )
                if returned_masked_attention.bool()[
                    newly_hidden_positions
                ].any():
                    raise ValueError(
                        "Qwen2-Audio re-enabled source positions requested "
                        "by modality masking."
                    )
            else:
                returned_masked_attention = requested_masked_attention

            if modality_masked_sample_count > 0:
                effective_emotion_label_mask = torch.zeros_like(
                    selected_tone_source_mask,
                    dtype=torch.bool,
                )
                effective_emotion_label_mask[
                    masked_forward_plan["emotion_forward_rows"]
                ] = emotion_label_mask.index_select(
                    0,
                    modality_masked_sample_indices,
                )
                if masked_attention_capture:
                    masked_attention_stats = self._emotion_source_attention_stats(
                        captured=masked_attention_capture,
                        emotion_label_mask=effective_emotion_label_mask,
                        attention_mask=returned_masked_attention,
                        source_masks={
                            "audio": selected_audio_source_mask,
                            "speech": selected_speech_source_mask,
                            "tone": (
                                tone_attention_source_mask.index_select(
                                    0, masked_forward_sample_indices
                                ) if tone_attention_source_mask is not None else None
                            ),
                        },
                    )
                    masked_attention_capture.clear()

        # Standard causal LM shift:
        # logits[:, t] predicts labels[:, t+1].
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        timestamp_masked_shift_logits = (
            timestamp_masked_logits[..., :-1, :]
            if timestamp_masked_logits is not None
            else None
        )
        modality_masked_shift_logits = (
            modality_masked_logits[..., :-1, :]
            if modality_masked_logits is not None
            else None
        )

        if start_timestamp_label_mask is not None:
            start_timestamp_label_mask = start_timestamp_label_mask[..., 1:].contiguous()

        if end_timestamp_label_mask is not None:
            end_timestamp_label_mask = end_timestamp_label_mask[..., 1:].contiguous()

        if emotion_label_mask is not None:
            emotion_label_mask = emotion_label_mask[..., 1:].contiguous()

        valid_sft_mask = shift_labels != -100
        sft_token_count = int(
            valid_sft_mask.sum().detach().cpu().item()
        )
        if not self.use_sft_loss or sft_token_count == 0:
            sft_loss = self._zero_like_loss(shift_logits)
        else:
            # The complete SFT objective always uses the ordinary unmasked
            # forward, including the first token of every emotion label.
            token_ce = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                reduction="none",
                ignore_index=-100,
            ).view_as(shift_labels)
            sft_loss = token_ce[valid_sft_mask].mean()

        timestamp_aux_shift_logits = None
        timestamp_shift_labels = None
        timestamp_start_label_mask = None
        timestamp_end_label_mask = None

        if (
            timestamp_masked_sample_count > 0
            and timestamp_unmasked_sample_count > 0
        ):
            timestamp_sample_indices = torch.cat(
                (
                    timestamp_masked_sample_indices,
                    timestamp_unmasked_sample_indices,
                ),
                dim=0,
            )
            timestamp_aux_shift_logits = torch.cat(
                (
                    timestamp_masked_shift_logits,
                    shift_logits.index_select(
                        0,
                        timestamp_unmasked_sample_indices,
                    ),
                ),
                dim=0,
            )
            timestamp_shift_labels = shift_labels.index_select(
                0,
                timestamp_sample_indices,
            )
            timestamp_start_label_mask = (
                start_timestamp_label_mask.index_select(
                    0,
                    timestamp_sample_indices,
                )
                if start_timestamp_label_mask is not None
                else None
            )
            timestamp_end_label_mask = (
                end_timestamp_label_mask.index_select(
                    0,
                    timestamp_sample_indices,
                )
                if end_timestamp_label_mask is not None
                else None
            )
        elif timestamp_masked_sample_count > 0:
            timestamp_aux_shift_logits = timestamp_masked_shift_logits
            timestamp_shift_labels = shift_labels.index_select(
                0,
                timestamp_masked_sample_indices,
            )
            timestamp_start_label_mask = (
                start_timestamp_label_mask.index_select(
                    0,
                    timestamp_masked_sample_indices,
                )
                if start_timestamp_label_mask is not None
                else None
            )
            timestamp_end_label_mask = (
                end_timestamp_label_mask.index_select(
                    0,
                    timestamp_masked_sample_indices,
                )
                if end_timestamp_label_mask is not None
                else None
            )
        elif timestamp_unmasked_sample_count > 0:
            if timestamp_unmasked_sample_count == batch_size:
                timestamp_aux_shift_logits = shift_logits
                timestamp_shift_labels = shift_labels
                timestamp_start_label_mask = start_timestamp_label_mask
                timestamp_end_label_mask = end_timestamp_label_mask
            else:
                timestamp_aux_shift_logits = shift_logits.index_select(
                    0,
                    timestamp_unmasked_sample_indices,
                )
                timestamp_shift_labels = shift_labels.index_select(
                    0,
                    timestamp_unmasked_sample_indices,
                )
                timestamp_start_label_mask = (
                    start_timestamp_label_mask.index_select(
                        0,
                        timestamp_unmasked_sample_indices,
                    )
                    if start_timestamp_label_mask is not None
                    else None
                )
                timestamp_end_label_mask = (
                    end_timestamp_label_mask.index_select(
                        0,
                        timestamp_unmasked_sample_indices,
                    )
                    if end_timestamp_label_mask is not None
                    else None
                )

        use_distance_coeff = (
            self.timestamp_distance_coeff_enabled
            and loss_schedule["distance_coefficient_active"]
            and timestamp_aux_shift_logits is not None
        )

        start_coeff = None
        start_coeff_tokens = 0
        start_distance_mean = None
        start_coeff_mean = None
        if use_distance_coeff:
            start_coeff, start_coeff_tokens, start_distance_mean, start_coeff_mean = (
                self._timestamp_distance_coefficients(
                    shift_logits=timestamp_aux_shift_logits,
                    shift_labels=timestamp_shift_labels,
                    shifted_mask=timestamp_start_label_mask,
                )
            )

        if timestamp_aux_shift_logits is None:
            start_timestamp_loss = self._zero_like_loss(shift_logits)
            start_timestamp_tokens = 0
            start_timestamp_samples = 0
        else:
            (
                start_timestamp_loss,
                start_timestamp_tokens,
                start_timestamp_samples,
            ) = self._masked_ce_loss_from_logits(
                shift_logits=timestamp_aux_shift_logits,
                shift_labels=timestamp_shift_labels,
                shifted_mask=timestamp_start_label_mask,
                token_weights=start_coeff,
            )

        end_coeff = None
        end_coeff_tokens = 0
        end_distance_mean = None
        end_coeff_mean = None
        if use_distance_coeff:
            end_coeff, end_coeff_tokens, end_distance_mean, end_coeff_mean = (
                self._timestamp_distance_coefficients(
                    shift_logits=timestamp_aux_shift_logits,
                    shift_labels=timestamp_shift_labels,
                    shifted_mask=timestamp_end_label_mask,
                )
            )

        if timestamp_aux_shift_logits is None:
            end_timestamp_loss = self._zero_like_loss(shift_logits)
            end_timestamp_tokens = 0
            end_timestamp_samples = 0
        else:
            (
                end_timestamp_loss,
                end_timestamp_tokens,
                end_timestamp_samples,
            ) = self._masked_ce_loss_from_logits(
                shift_logits=timestamp_aux_shift_logits,
                shift_labels=timestamp_shift_labels,
                shifted_mask=timestamp_end_label_mask,
                token_weights=end_coeff,
            )

        (
            emotion_loss,
            emotion_tokens,
            emotion_samples,
            emotion_position_stats,
        ) = self._restricted_emotion_ce_loss(
            shift_logits=shift_logits,
            shift_labels=shift_labels,
            shifted_mask=(
                emotion_label_mask if self.use_emotion_loss else None
            ),
            emotion_token_ids=self.emotion_token_ids,
            max_logged_spans=self.MAX_LOGGED_EMOTION_SPANS,
            alternate_shift_logits=modality_masked_shift_logits,
            alternate_sample_mask=modality_masked_samples,
            alternate_sample_indices=modality_masked_sample_indices,
            alternate_forward_rows=(
                masked_forward_plan["emotion_forward_rows"]
                if modality_masked_sample_count > 0
                else None
            ),
            tone_masked_sample_mask=tone_only_masked_samples,
            tone_audio_masked_sample_mask=(
                tone_audio_masked_samples
            ),
            tone_speech_masked_sample_mask=(
                tone_speech_masked_samples
            ),
        )
        restricted_modality_masked_tokens = int(
            emotion_position_stats["modality_masked_tokens"]
            .detach()
            .cpu()
            .item()
        )
        restricted_tone_masked_tokens = int(
            emotion_position_stats["tone_masked_tokens"]
            .detach()
            .cpu()
            .item()
        )
        restricted_tone_audio_masked_tokens = int(
            emotion_position_stats["tone_audio_masked_tokens"]
            .detach()
            .cpu()
            .item()
        )
        restricted_tone_speech_masked_tokens = int(
            emotion_position_stats["tone_speech_masked_tokens"]
            .detach()
            .cpu()
            .item()
        )
        expected_modality_masked_tokens = (
            int(
                (
                    emotion_label_mask.bool()
                    & modality_masked_samples.bool().unsqueeze(-1)
                )
                .sum()
                .detach()
                .cpu()
                .item()
            )
            if emotion_label_mask is not None
            and modality_masked_samples is not None
            else 0
        )
        if (
            restricted_modality_masked_tokens
            != expected_modality_masked_tokens
        ):
            raise ValueError(
                "Selected modality-masked samples and restricted-emotion "
                "token counts differ: "
                f"{expected_modality_masked_tokens} != "
                f"{restricted_modality_masked_tokens}."
            )

        loss = (
            active_sft_loss_weight * sft_loss
            + active_start_timestamp_loss_weight * start_timestamp_loss
            + active_end_timestamp_loss_weight * end_timestamp_loss
            + active_emotion_loss_weight * emotion_loss
        )

        # Accumulate detached statistics for the next Trainer log.
        # Logging leaves the loss and gradients unchanged.
        if model.training:
            sft_tokens = int(valid_sft_mask.sum().detach().cpu().item())
            if self.use_sft_loss:
                self._accumulate_diagnostic_mean(
                    "sft_ce",
                    sft_loss,
                    sft_tokens,
                )
            for weight_name, weight_value in (
                (
                    "active_sft_loss_weight",
                    active_sft_loss_weight,
                ),
                (
                    "active_start_timestamp_loss_weight",
                    active_start_timestamp_loss_weight,
                ),
                (
                    "active_end_timestamp_loss_weight",
                    active_end_timestamp_loss_weight,
                ),
                (
                    "active_emotion_loss_weight",
                    active_emotion_loss_weight,
                ),
            ):
                self._accumulate_diagnostic_mean(
                    weight_name,
                    torch.as_tensor(
                        weight_value,
                        device=loss.device,
                        dtype=torch.float32,
                    ),
                    1,
                )
            self._accumulate_diagnostic_mean(
                "start_timestamp_aux",
                start_timestamp_loss,
                start_timestamp_samples,
            )
            self._accumulate_diagnostic_mean(
                "end_timestamp_aux",
                end_timestamp_loss,
                end_timestamp_samples,
            )
            self._accumulate_diagnostic_mean(
                "start_timestamp_distance_coefficient",
                start_coeff_mean,
                start_coeff_tokens,
            )
            self._accumulate_diagnostic_mean(
                "end_timestamp_distance_coefficient",
                end_coeff_mean,
                end_coeff_tokens,
            )
            self._accumulate_diagnostic_mean(
                "emotion_aux",
                emotion_loss,
                emotion_samples,
            )
            self._accumulate_diagnostic_count(
                "emotion_tokens",
                emotion_tokens,
                loss,
            )

            self._accumulate_diagnostic_tensor(
                "emotion_position_ce_sums",
                emotion_position_stats["ce_sums"],
            )
            self._accumulate_diagnostic_tensor(
                "emotion_position_sample_count",
                emotion_position_stats["sample_count"],
            )

            if modality_mask_eligible_samples > 0:
                self._accumulate_diagnostic_count(
                    "modality_mask_eligible_samples",
                    modality_mask_eligible_samples,
                    loss,
                )
                self._accumulate_diagnostic_count(
                    "modality_mask_selected_samples",
                    modality_masked_sample_count,
                    loss,
                )
                self._accumulate_diagnostic_count(
                    "modality_mask_tone_only_selected_samples",
                    tone_only_masked_sample_count,
                    loss,
                )
                self._accumulate_diagnostic_count(
                    "modality_mask_tone_audio_selected_samples",
                    tone_audio_masked_sample_count,
                    loss,
                )
                self._accumulate_diagnostic_count(
                    "modality_mask_tone_speech_selected_samples",
                    tone_speech_masked_sample_count,
                    loss,
                )

            if restricted_tone_masked_tokens > 0:
                self._accumulate_diagnostic_tensor(
                    "tone_visible_emotion_ce_sum",
                    emotion_position_stats["tone_visible_ce_sum"],
                )
                self._accumulate_diagnostic_tensor(
                    "tone_masked_emotion_ce_sum",
                    emotion_position_stats["tone_masked_ce_sum"],
                )
                self._accumulate_diagnostic_count(
                    "tone_masked_emotion_tokens",
                    restricted_tone_masked_tokens,
                    loss,
                )

            if restricted_tone_audio_masked_tokens > 0:
                self._accumulate_diagnostic_tensor(
                    "tone_audio_visible_emotion_ce_sum",
                    emotion_position_stats[
                        "tone_audio_visible_ce_sum"
                    ],
                )
                self._accumulate_diagnostic_tensor(
                    "tone_audio_masked_emotion_ce_sum",
                    emotion_position_stats[
                        "tone_audio_masked_ce_sum"
                    ],
                )
                self._accumulate_diagnostic_count(
                    "tone_audio_masked_emotion_tokens",
                    restricted_tone_audio_masked_tokens,
                    loss,
                )

            if restricted_tone_speech_masked_tokens > 0:
                self._accumulate_diagnostic_tensor(
                    "tone_speech_visible_emotion_ce_sum",
                    emotion_position_stats[
                        "tone_speech_visible_ce_sum"
                    ],
                )
                self._accumulate_diagnostic_tensor(
                    "tone_speech_masked_emotion_ce_sum",
                    emotion_position_stats[
                        "tone_speech_masked_ce_sum"
                    ],
                )
                self._accumulate_diagnostic_count(
                    "tone_speech_masked_emotion_tokens",
                    restricted_tone_speech_masked_tokens,
                    loss,
                )

            for view, stats in (("", attention_stats), ("masked_", masked_attention_stats)):
                if stats is None:
                    continue
                prefix = f"emotion_attention_{view}"
                self._accumulate_diagnostic_count(
                    f"{prefix}query_count", stats["query_count"], loss,
                )
                self._accumulate_diagnostic_tensor(
                    f"{prefix}span_counts", stats["span_counts"],
                )
                for category, category_sum in stats["category_sums"].items():
                    self._accumulate_diagnostic_tensor(
                        f"{prefix}{category}_sum", category_sum,
                    )
                    self._accumulate_diagnostic_tensor(
                        f"{prefix}{category}_span_sums", stats["span_sums"][category],
                    )

        return (loss, outputs) if return_outputs else loss

class DatasetWarmupCallback(TrainerCallback):
    """Update the training dataset's active curriculum stage from TrainerState."""

    def __init__(self, train_dataset):
        self.train_dataset = train_dataset
        self._last_printed_stage = None

    def _set_epoch_from_state(self, state):
        epoch = getattr(state, "epoch", None)
        if hasattr(self.train_dataset, "set_epoch"):
            self.train_dataset.set_epoch(0.0 if epoch is None else epoch)
        return 0.0 if epoch is None else float(epoch)

    def _maybe_print(self, state):
        if not getattr(state, "is_world_process_zero", False):
            return
        if not hasattr(self.train_dataset, "using_single_span_dataset_warmup"):
            return

        active = bool(self.train_dataset.using_single_span_dataset_warmup())
        stage = "single_span_dataset_warmup" if active else "full_mixture_dataset"
        if stage == self._last_printed_stage:
            return

        self._last_printed_stage = stage
        print(
            f"[dataset-stage] epoch={getattr(self.train_dataset, 'current_epoch', 0.0):.4f} "
            f"stage={stage} "
            f"single_span_warmup_epochs={getattr(self.train_dataset, 'single_span_dataset_warmup_epochs', 0.0)}"
        )

    def on_train_begin(self, args, state, control, **kwargs):
        self._set_epoch_from_state(state)
        self._maybe_print(state)

    def on_epoch_begin(self, args, state, control, **kwargs):
        self._set_epoch_from_state(state)
        self._maybe_print(state)

    def on_step_end(self, args, state, control, **kwargs):
        # Use fractional epochs so non-integer SINGLE_SPAN_DATASET_WARMUP_EPOCHS
        # values take effect at the right step.
        self._set_epoch_from_state(state)
        self._maybe_print(state)
