"""Collator for audio emotion training."""

from .backbones import audio_token_for
from collections import defaultdict
import torch
from .annotations import (
    find_emotion_label_char_spans,
    find_sentiment_label_char_spans,
    find_speech_token_char_spans,
    find_timestamp_start_end_char_spans,
    find_tone_token_char_spans,
    make_timestamp_tokens,
    parse_ts_token,
)
from .config import (
    EMOTION_AUXILIARY_LABELS,
    EMOTION_MAP,
    MAX_SECONDS,
    SPEECH_EMOTION_SYSTEM_PROMPT,
    SPEECH_EMOTION_USER_PROMPT,
    SPEECH_TIMESTAMP_EMOTION_SYSTEM_PROMPT,
    SPEECH_TIMESTAMP_EMOTION_USER_PROMPT,
    SPEECH_TIMESTAMP_SENTIMENT_EMOTION_SYSTEM_PROMPT,
    SPEECH_TIMESTAMP_SENTIMENT_EMOTION_USER_PROMPT,
    SPEECH_TIMESTAMP_TONE_EMOTION_SYSTEM_PROMPT,
    SPEECH_TIMESTAMP_TONE_EMOTION_USER_PROMPT,
    TARGET_MODE,
    TIMESTAMP_EMOTION_SYSTEM_PROMPT,
    TIMESTAMP_EMOTION_USER_PROMPT,
    TIMESTAMP_STEP,
    TONE_TIMESTAMP_EMOTION_SYSTEM_PROMPT,
    TONE_TIMESTAMP_EMOTION_USER_PROMPT,
    USE_EMOTION_LOSS,
)

class QwenAudioCollator:
    def __init__(
        self,
        processor,
        sr=16000,
        target_mode=TARGET_MODE,
    ):
        self.processor = processor
        self.sr = sr
        self.target_mode = target_mode

        timestamp_tokens = make_timestamp_tokens(
            max_time=MAX_SECONDS,
            step=TIMESTAMP_STEP,
        )
        timestamp_ids = self.processor.tokenizer.convert_tokens_to_ids(
            timestamp_tokens
        )
        if not isinstance(timestamp_ids, list):
            timestamp_ids = [timestamp_ids]

        self.timestamp_id_to_value = {}
        for token, token_id in zip(timestamp_tokens, timestamp_ids):
            if token_id is None:
                continue
            token_id = int(token_id)
            if token_id < 0:
                continue
            value = parse_ts_token(token)
            if value is None:
                continue
            self.timestamp_id_to_value[token_id] = float(value)

        if self.target_mode == "speech_emotion":
            self.system_prompt = SPEECH_EMOTION_SYSTEM_PROMPT
            self.user_prompt = SPEECH_EMOTION_USER_PROMPT
        elif self.target_mode == "speech_timestamp_emotion":
            self.system_prompt = SPEECH_TIMESTAMP_EMOTION_SYSTEM_PROMPT
            self.user_prompt = SPEECH_TIMESTAMP_EMOTION_USER_PROMPT
        elif self.target_mode == "speech_timestamp_sentiment_emotion":
            self.system_prompt = SPEECH_TIMESTAMP_SENTIMENT_EMOTION_SYSTEM_PROMPT
            self.user_prompt = SPEECH_TIMESTAMP_SENTIMENT_EMOTION_USER_PROMPT
        elif self.target_mode == "speech_timestamp_tone_emotion":
            self.system_prompt = SPEECH_TIMESTAMP_TONE_EMOTION_SYSTEM_PROMPT
            self.user_prompt = SPEECH_TIMESTAMP_TONE_EMOTION_USER_PROMPT
        elif self.target_mode == "tone_timestamp_emotion":
            self.system_prompt = TONE_TIMESTAMP_EMOTION_SYSTEM_PROMPT
            self.user_prompt = TONE_TIMESTAMP_EMOTION_USER_PROMPT
        elif self.target_mode == "timestamp_emotion":
            self.system_prompt = TIMESTAMP_EMOTION_SYSTEM_PROMPT
            self.user_prompt = TIMESTAMP_EMOTION_USER_PROMPT
        else:
            raise ValueError(f"Unsupported TARGET_MODE: {self.target_mode!r}")

        self.assistant_prefix_ids = self.processor.tokenizer(
            "<|im_start|>assistant\n",
            add_special_tokens=False,
        )["input_ids"]
        if not self.assistant_prefix_ids:
            raise ValueError("Could not tokenize the assistant prefix.")

        # First tokenizer token for each valid emotion label in the same
        # "[emotion] label" context used by generation. These IDs are used by
        # evaluation confidence logging and the restricted emotion loss.
        self.emotion_label_to_first_token_id = {}
        for label in sorted(set(EMOTION_MAP.values()) - {"other", "unknown"}):
            probe_text = f"[emotion] {label}"
            label_start = len("[emotion] ")
            encoding = self.processor.tokenizer(
                probe_text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            offsets = encoding.get("offset_mapping")
            token_ids = encoding["input_ids"]
            if offsets is None or len(offsets) != len(token_ids):
                raise ValueError(
                    "Emotion confidence logging requires tokenizer offset mappings."
                )
            positions = [
                token_idx
                for token_idx, (start, end) in enumerate(offsets)
                if end > label_start and start < len(probe_text)
            ]
            if not positions:
                raise ValueError(
                    f"Could not tokenize emotion label for confidence: {label!r}."
                )
            self.emotion_label_to_first_token_id[label] = int(
                token_ids[positions[0]]
            )

        token_id_to_labels = defaultdict(list)
        for label, token_id in self.emotion_label_to_first_token_id.items():
            token_id_to_labels[token_id].append(label)

        collisions = {
            token_id: labels
            for token_id, labels in token_id_to_labels.items()
            if len(labels) > 1
        }
        if collisions and USE_EMOTION_LOSS:
            raise ValueError(
                "Restricted first-token emotion loss cannot distinguish "
                f"labels that share a first token ID: {collisions}."
            )

        self.emotion_first_token_ids = tuple(
            self.emotion_label_to_first_token_id[label]
            for label in EMOTION_AUXILIARY_LABELS
        )
        self.emotion_first_token_id_set = set(
            self.emotion_first_token_ids
        )

    def _char_span_to_token_mask(
        self,
        offsets,
        text,
        char_start,
        char_end,
        seq_len,
    ):
        """
        Convert a rendered-text character span to tokenizer-only positions.

        The normal path reuses the one offset mapping already calculated for the
        sample. Prefix tokenization is retained only as a compatibility fallback
        for tokenizers that do not provide offsets.
        """
        mask = torch.zeros(seq_len, dtype=torch.bool)

        if char_start is None or char_end is None or char_end <= char_start:
            return mask

        if offsets is not None:
            for token_idx, (start, end) in enumerate(offsets):
                if token_idx >= seq_len:
                    break

                if end > char_start and start < char_end:
                    mask[token_idx] = True
            return mask

        # Fallback: map span boundaries by tokenized prefix lengths.
        try:
            start_ids = self.processor.tokenizer(
                text[:char_start],
                add_special_tokens=False,
            )["input_ids"]
            end_ids = self.processor.tokenizer(
                text[:char_end],
                add_special_tokens=False,
            )["input_ids"]

            start_idx = min(len(start_ids), seq_len)
            end_idx = min(len(end_ids), seq_len)

            if end_idx > start_idx:
                mask[start_idx:end_idx] = True
        except Exception:
            pass

        return mask


    @staticmethod
    def _align_unexpanded_to_processed(
        unexpanded_ids,
        processed_ids,
        processed_positions,
        audio_token_id,
    ):
        """
        Map tokenizer-only positions to the processor's final input positions.

        Qwen2AudioProcessor can replace one <|AUDIO|> placeholder with many
        consecutive audio-token IDs. All text tokens retain their order, so the
        only permitted difference is repetition of that audio token.
        """
        mapping = {}
        source_idx = 0
        processed_idx = 0

        while source_idx < len(unexpanded_ids):
            if processed_idx >= len(processed_ids):
                raise ValueError(
                    "Processed input ended before the tokenizer-only sequence "
                    "could be aligned."
                )

            source_id = int(unexpanded_ids[source_idx])
            processed_id = int(processed_ids[processed_idx])

            if source_id != processed_id:
                raise ValueError(
                    "Tokenizer-only and processor input IDs differ outside the "
                    f"audio expansion at source index {source_idx}: "
                    f"{source_id} != {processed_id}."
                )

            mapping[source_idx] = int(processed_positions[processed_idx])

            if audio_token_id is not None and source_id == audio_token_id:
                # One tokenizer placeholder may become a run of audio tokens.
                while (
                    processed_idx + 1 < len(processed_ids)
                    and int(processed_ids[processed_idx + 1]) == audio_token_id
                ):
                    processed_idx += 1

            source_idx += 1
            processed_idx += 1

        if processed_idx != len(processed_ids):
            raise ValueError(
                "Processed input contains unmatched tokens after aligning the "
                "tokenizer-only sequence."
            )

        return mapping


    @staticmethod
    def _find_last_subsequence(sequence, subsequence):
        """Return the start of the last exact token subsequence, or -1."""
        n = len(subsequence)
        if n == 0 or n > len(sequence):
            return -1
        for start in range(len(sequence) - n, -1, -1):
            if sequence[start:start + n] == subsequence:
                return start
        return -1

    def build_prompt_only(self):
        return [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.system_prompt}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "audio"},
                    {"type": "text", "text": self.user_prompt},
                ],
            },
        ]

    def __call__(self, batch):
        texts = []
        audios = []
        target_texts = []

        for ex in batch:
            conversation = self.build_prompt_only() + [
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": ex["final_target_text"]}],
                }
            ]

            text = self.processor.apply_chat_template(
                conversation,
                add_generation_prompt=False,
                tokenize=False,
            )

            texts.append(text)
            audios.append(ex["audio"])
            target_texts.append(ex["final_target_text"])

        batch = self.processor(
            text=texts,
            audio=audios,
            sampling_rate=self.sr,
            padding=True,
            padding_side=self.processor.tokenizer.padding_side,
            return_tensors="pt",
        )

        labels = batch["input_ids"].clone()
        attention_mask = batch.get("attention_mask")

        if attention_mask is not None:
            labels[attention_mask == 0] = -100

        audio_token_id = self.processor.tokenizer.convert_tokens_to_ids(audio_token_for(self.processor))
        if audio_token_id is not None:
            audio_token_id = int(audio_token_id)

        token_position_maps = []
        unexpanded_lengths = []
        unexpanded_offsets = []
        assistant_starts = []
        target_starts = []

        for i, text in enumerate(texts):
            target_start = text.rfind(target_texts[i])
            if target_start < 0:
                raise ValueError("Could not locate target text in rendered conversation.")
            target_end = target_start + len(target_texts[i])

            offsets = None
            try:
                unexpanded_encoding = self.processor.tokenizer(
                    text,
                    add_special_tokens=False,
                    return_offsets_mapping=True,
                )
                unexpanded_ids = unexpanded_encoding["input_ids"]
                offsets = unexpanded_encoding.get("offset_mapping")
                if offsets is None or len(offsets) != len(unexpanded_ids):
                    offsets = None
            except Exception:
                unexpanded_encoding = self.processor.tokenizer(
                    text,
                    add_special_tokens=False,
                )
                unexpanded_ids = unexpanded_encoding["input_ids"]

            if offsets is not None:
                target_token_indices = [
                    token_idx
                    for token_idx, (start, end) in enumerate(offsets)
                    if end > start and end > target_start and start < target_end
                ]
                if not target_token_indices:
                    raise ValueError(
                        "Could not derive the assistant-target boundary from "
                        "the tokenizer offset mapping."
                    )
                assistant_source_idx = target_token_indices[0]
            else:
                prefix_ids = self.processor.tokenizer(
                    text[:target_start],
                    add_special_tokens=False,
                )["input_ids"]
                prefix_len = len(prefix_ids)
                if unexpanded_ids[:prefix_len] != prefix_ids:
                    raise ValueError(
                        "Assistant-prefix tokenization is not a prefix of the "
                        "full rendered conversation."
                    )
                assistant_source_idx = prefix_len

            if (
                assistant_source_idx < 0
                or assistant_source_idx >= len(unexpanded_ids)
            ):
                raise ValueError("Invalid assistant-target token boundary.")

            if attention_mask is None:
                valid_positions = torch.arange(
                    batch["input_ids"].shape[1],
                    device=batch["input_ids"].device,
                )
            else:
                valid_positions = torch.nonzero(
                    attention_mask[i].bool(),
                    as_tuple=False,
                ).squeeze(-1)

            processed_ids = batch["input_ids"][i, valid_positions].tolist()
            mapping = self._align_unexpanded_to_processed(
                unexpanded_ids=unexpanded_ids,
                processed_ids=processed_ids,
                processed_positions=valid_positions.tolist(),
                audio_token_id=audio_token_id,
            )

            assistant_start = mapping[assistant_source_idx]
            labels[i, :assistant_start] = -100

            token_position_maps.append(mapping)
            unexpanded_lengths.append(len(unexpanded_ids))
            unexpanded_offsets.append(offsets)
            assistant_starts.append(assistant_start)
            target_starts.append(target_start)

        # Mask start and end timestamp tokens separately so each has its own CE
        # weight. Each span contributes one start token and one end token.
        start_timestamp_label_mask = torch.zeros_like(labels, dtype=torch.bool)
        end_timestamp_label_mask = torch.zeros_like(labels, dtype=torch.bool)

        # Mask the first token of each label after [emotion] for auxiliary CE.
        # Later label tokens still receive the normal SFT loss.
        emotion_label_mask = torch.zeros_like(labels, dtype=torch.bool)

        # Source-token groups used by modality masking and the final-layer
        # attention diagnostic. Speech means the quoted transcript text. The
        # existing tone_source_mask key represents the available affective
        # context: a tone description or, in the sentiment target mode, the
        # sentiment label. Structural markers, speaker labels, timestamps, and
        # prompt examples are excluded.
        if audio_token_id is None:
            audio_source_mask = torch.zeros_like(labels, dtype=torch.bool)
        else:
            audio_source_mask = batch["input_ids"].eq(audio_token_id)
        if attention_mask is not None:
            audio_source_mask &= attention_mask.bool()

        speech_source_mask = torch.zeros_like(labels, dtype=torch.bool)
        tone_source_mask = torch.zeros_like(labels, dtype=torch.bool)
        # Logging must not count sentiment labels as tone. Preserve the existing
        # combined affective-context mask for the training objective.
        tone_attention_source_mask = torch.zeros_like(labels, dtype=torch.bool)
        # Require a non-empty transcript for every emotion span so each masking
        # choice leaves a usable source of evidence.
        speech_content_available = torch.zeros(
            labels.size(0),
            dtype=torch.bool,
        )

        for i, (rendered_text, target_text, target_start) in enumerate(
            zip(texts, target_texts, target_starts)
        ):
            mapping = token_position_maps[i]
            unexpanded_len = unexpanded_lengths[i]
            offsets = unexpanded_offsets[i]

            def map_unexpanded_mask(unexpanded_mask):
                processed_mask = torch.zeros_like(labels[i], dtype=torch.bool)
                for source_idx in torch.nonzero(
                    unexpanded_mask,
                    as_tuple=False,
                ).squeeze(-1).tolist():
                    processed_idx = mapping.get(int(source_idx))
                    if processed_idx is None:
                        raise ValueError(
                            f"Missing processed position for token index {source_idx}."
                        )
                    processed_mask[processed_idx] = True
                return processed_mask

            speech_char_spans = find_speech_token_char_spans(target_text)
            for span_start, span_end in speech_char_spans:
                unexpanded_mask = self._char_span_to_token_mask(
                    offsets=offsets,
                    text=rendered_text,
                    char_start=target_start + span_start,
                    char_end=target_start + span_end,
                    seq_len=unexpanded_len,
                )
                speech_source_mask[i] |= map_unexpanded_mask(unexpanded_mask)

            for span_start, span_end in find_tone_token_char_spans(target_text):
                unexpanded_mask = self._char_span_to_token_mask(
                    offsets=offsets,
                    text=rendered_text,
                    char_start=target_start + span_start,
                    char_end=target_start + span_end,
                    seq_len=unexpanded_len,
                )
                tone_source_mask[i] |= map_unexpanded_mask(unexpanded_mask)

            tone_attention_source_mask[i] = tone_source_mask[i].clone()

            for span_start, span_end in find_sentiment_label_char_spans(
                target_text
            ):
                unexpanded_mask = self._char_span_to_token_mask(
                    offsets=offsets,
                    text=rendered_text,
                    char_start=target_start + span_start,
                    char_end=target_start + span_end,
                    seq_len=unexpanded_len,
                )
                tone_source_mask[i] |= map_unexpanded_mask(unexpanded_mask)

            start_ts_spans, end_ts_spans = find_timestamp_start_end_char_spans(target_text)
            for span_start, span_end in start_ts_spans:
                char_start = target_start + span_start
                char_end = target_start + span_end
                unexpanded_mask = self._char_span_to_token_mask(
                    offsets=offsets,
                    text=rendered_text,
                    char_start=char_start,
                    char_end=char_end,
                    seq_len=unexpanded_len,
                )
                start_timestamp_label_mask[i] |= map_unexpanded_mask(unexpanded_mask)

            for span_start, span_end in end_ts_spans:
                char_start = target_start + span_start
                char_end = target_start + span_end
                unexpanded_mask = self._char_span_to_token_mask(
                    offsets=offsets,
                    text=rendered_text,
                    char_start=char_start,
                    char_end=char_end,
                    seq_len=unexpanded_len,
                )
                end_timestamp_label_mask[i] |= map_unexpanded_mask(unexpanded_mask)

            emotion_spans = find_emotion_label_char_spans(target_text)
            normalized_speech_spans = [
                target_text[span_start:span_end]
                .strip()
                .lower()
                .strip(". ")
                for span_start, span_end in speech_char_spans
            ]
            speech_content_available[i] = (
                len(speech_char_spans) == len(emotion_spans)
                and len(speech_char_spans) > 0
                and all(
                    transcript != "empty"
                    for transcript in normalized_speech_spans
                )
            )

            for span_start, span_end in emotion_spans:
                char_start = target_start + span_start
                char_end = target_start + span_end
                unexpanded_mask = self._char_span_to_token_mask(
                    offsets=offsets,
                    text=rendered_text,
                    char_start=char_start,
                    char_end=char_end,
                    seq_len=unexpanded_len,
                )
                processed_emotion_mask = map_unexpanded_mask(unexpanded_mask)
                emotion_token_positions = torch.nonzero(
                    processed_emotion_mask,
                    as_tuple=False,
                ).squeeze(-1)

                if emotion_token_positions.numel() == 0:
                    raise ValueError(
                        "Could not align the first token of an emotion label."
                    )

                first_emotion_position = int(emotion_token_positions[0].item())
                first_emotion_token_id = int(
                    batch["input_ids"][i, first_emotion_position].item()
                )
                if first_emotion_token_id not in self.emotion_first_token_id_set:
                    emotion_label = target_text[span_start:span_end]
                    raise ValueError(
                        "Emotion first token is not in the restricted emotion "
                        f"candidate set: label={emotion_label!r}, "
                        f"token_id={first_emotion_token_id}."
                    )

                emotion_label_mask[i, first_emotion_position] = True

            expected_timestamps = len(start_ts_spans)
            actual_start_timestamps = int(start_timestamp_label_mask[i].sum().item())
            actual_end_timestamps = int(end_timestamp_label_mask[i].sum().item())

            if (
                actual_start_timestamps != expected_timestamps
                or actual_end_timestamps != expected_timestamps
            ):
                raise ValueError(
                    "Timestamp auxiliary-mask alignment failed: "
                    f"expected {expected_timestamps} start/end tokens, got "
                    f"{actual_start_timestamps}/{actual_end_timestamps}."
                )

            expected_emotion_tokens = len(emotion_spans)
            actual_emotion_tokens = int(emotion_label_mask[i].sum().item())

            if actual_emotion_tokens != expected_emotion_tokens:
                raise ValueError(
                    "Emotion first-token mask alignment failed: "
                    f"expected {expected_emotion_tokens} emotion tokens, "
                    f"got {actual_emotion_tokens}."
                )

            if (
                start_timestamp_label_mask[i, :assistant_starts[i]].any()
                or end_timestamp_label_mask[i, :assistant_starts[i]].any()
                or emotion_label_mask[i, :assistant_starts[i]].any()
                or speech_source_mask[i, :assistant_starts[i]].any()
                or tone_source_mask[i, :assistant_starts[i]].any()
            ):
                raise ValueError("An assistant-target mask points into the prompt.")

            if (speech_source_mask[i] & tone_source_mask[i]).any():
                raise ValueError(
                    "Speech and affective-context source masks overlap."
                )

        start_timestamp_label_mask = start_timestamp_label_mask & (labels != -100)
        end_timestamp_label_mask = end_timestamp_label_mask & (labels != -100)
        emotion_label_mask = emotion_label_mask & (labels != -100)
        speech_source_mask &= labels != -100
        tone_source_mask &= labels != -100

        batch["labels"] = labels
        batch["start_timestamp_label_mask"] = start_timestamp_label_mask
        batch["end_timestamp_label_mask"] = end_timestamp_label_mask
        batch["emotion_label_mask"] = emotion_label_mask
        batch["audio_source_mask"] = audio_source_mask
        batch["speech_source_mask"] = speech_source_mask
        batch["tone_source_mask"] = tone_source_mask
        batch["tone_attention_source_mask"] = (
            tone_attention_source_mask & (labels != -100)
        )
        batch["speech_content_available"] = speech_content_available

        return batch
