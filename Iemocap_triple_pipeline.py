# # from pathlib import Path
# # import json
# # import re

# # import torch
# # import soundfile as sf

# # from transformers import AutoTokenizer, AutoModelForCausalLM


# # # =========================
# # # Generic helpers
# # # =========================

# # def make_safe_id(x: str) -> str:
# #     x = str(x)
# #     x = Path(x).stem
# #     x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
# #     return x


# # def strip_tone_prefix(tone: str) -> str:
# #     tone = re.sub(r"^\[tone\]\s*:?", "", str(tone), flags=re.IGNORECASE).strip()
# #     tone = re.sub(r"^tone\s*:?", "", tone, flags=re.IGNORECASE).strip()
# #     return tone


# # def read_jsonl(path: Path):
# #     records = []
# #     with path.open("r", encoding="utf-8") as f:
# #         for line in f:
# #             line = line.strip()
# #             if line:
# #                 records.append(json.loads(line))
# #     return records


# # def get_audio_duration(audio_path: Path):
# #     try:
# #         info = sf.info(str(audio_path))
# #         return float(info.frames) / float(info.samplerate)
# #     except Exception:
# #         return None


# # # =========================
# # # Flamingo Next Think
# # # =========================

# # def load_flamingo_next(
# #     model_id: str = "nvidia/audio-flamingo-next-think-hf",
# #     dtype=torch.bfloat16,
# # ):
# #     from transformers import AutoModel, AutoProcessor

# #     processor = AutoProcessor.from_pretrained(model_id)

# #     model = AutoModel.from_pretrained(
# #         model_id,
# #         torch_dtype=dtype,
# #         device_map="auto",
# #     )

# #     model.eval()
# #     return model, processor


# # def extract_final_answer(text: str) -> str:
# #     text = text.strip()

# #     text = re.sub(
# #         r"<think>.*?</think>",
# #         "",
# #         text,
# #         flags=re.DOTALL,
# #     ).strip()

# #     patterns = [
# #         r"Final answer\s*:\s*(.*)",
# #         r"Final\s*:\s*(.*)",
# #         r"Answer\s*:\s*(.*)",
# #         r"Output\s*:\s*(.*)",
# #     ]

# #     for p in patterns:
# #         m = re.search(p, text, flags=re.IGNORECASE | re.DOTALL)
# #         if m:
# #             text = m.group(1).strip()
# #             break

# #     return " ".join(text.split())


# # def clean_tone_description(text: str) -> str:
# #     text = extract_final_answer(text)

# #     text = re.sub(r"^\[tone\]\s*:?", "", text, flags=re.IGNORECASE).strip()
# #     text = re.sub(r"^tone\s*:?", "", text, flags=re.IGNORECASE).strip()

# #     text = text.strip(" .,\n\t")

# #     if not text:
# #         text = "unclear vocal tone"

# #     return text


# # def build_event_context(events):
# #     lines = []

# #     for e in events:
# #         speaker = e.get("speaker", "speaker_unknown")
# #         utterance = e.get("utterance", "")
# #         start = float(e.get("start", 0.0))
# #         end = float(e.get("end", 0.0))

# #         lines.append(
# #             f'<{speaker}> [speech]: "{utterance}" '
# #             f'from <|{start:.2f}|>s to <|{end:.2f}|>s'
# #         )

# #     return "\n".join(lines)


# # @torch.inference_mode()
# # def generate_flamingo_tone(
# #     audio_path: Path,
# #     model,
# #     processor,
# #     max_new_tokens: int = 8192,
# # ):
# #     prompt = (
# #         "Reason step by step with timestamps before answering each segment. "
# #         "For each segment, first say what the speakers said, then describe each speaker's vocal tone. The segments are not related"
# #         "Focus on the audio and do not infer the emotion label. "
# #         "Mention audible affective cues such as pitch, loudness, speaking rate, pauses, tension, laughter, "
# #         "sighing, crying, shouting, whispering, breathiness, or uncertainty if audible. "
# #         "For each speaker, follow the following format: "
# #         "<speaker> [speech]: transcript,  [tone]: description."
# #     )

# #     conversation = [
# #         {
# #             "role": "user",
# #             "content": [
# #                 {"type": "text", "text": prompt},
# #                 {"type": "audio", "path": str(audio_path)},
# #             ],
# #         }
# #     ]

# #     batch = processor.apply_chat_template(
# #         conversation,
# #         tokenize=True,
# #         return_dict=True,
# #     ).to(model.device)

# #     if "input_features" in batch:
# #         batch["input_features"] = batch["input_features"].to(model.dtype)

# #     generated = model.generate(
# #         **batch,
# #         max_new_tokens=max_new_tokens,
# #         repetition_penalty=1.2,
# #     )

# #     prompt_len = batch["input_ids"].shape[1]
# #     completion = generated[:, prompt_len:]

# #     output = processor.batch_decode(
# #         completion,
# #         skip_special_tokens=True,
# #         clean_up_tokenization_spaces=False,
# #     )[0]

# #     tone = clean_tone_description(output)
# #     return tone, output


# # # =========================
# # # Optional Qwen tone cleaner
# # # =========================

# # def load_tone_extractor_llm(
# #     model_id: str = "Qwen/Qwen2.5-14B-Instruct",
# #     dtype=torch.bfloat16,
# # ):
# #     tokenizer = AutoTokenizer.from_pretrained(model_id)

# #     model_llm = AutoModelForCausalLM.from_pretrained(
# #         model_id,
# #         torch_dtype=dtype,
# #         device_map="auto",
# #     ).eval()

# #     return model_llm, tokenizer


# # @torch.inference_mode()
# # def extract_tone_with_llm(
# #     text: str,
# #     model_llm,
# #     formatting,
# #     tokenizer,
# #     max_new_tokens: int = 512,
# # ):
# #     prompt = f"""
# # You are a tone-output cleaner.
# # Extract only the final timestamped tone lines from the input.
# # Do not add new information.
# # Do not infer emotion labels.

# # Required format:
# # {formatting}

# # Input:
# # {text}

# # Output:
# # """.strip()

# #     messages = [{"role": "user", "content": prompt}]

# #     formatted_prompt = tokenizer.apply_chat_template(
# #         messages,
# #         tokenize=False,
# #         add_generation_prompt=True,
# #     )

# #     inputs = tokenizer(
# #         formatted_prompt,
# #         return_tensors="pt",
# #     ).to(model_llm.device)

# #     output = model_llm.generate(
# #         **inputs,
# #         max_new_tokens=max_new_tokens,
# #         do_sample=False,
# #     )

# #     completion = output[:, inputs["input_ids"].shape[1]:]

# #     decoded = tokenizer.decode(
# #         completion[0],
# #         skip_special_tokens=True,
# #     )
# #     return clean_tone_description(decoded)


# # # =========================
# # # Target formatting
# # # =========================

# # def build_target_text_from_events(events):
# #     parts = []

# #     for event in events:
# #         tone = strip_tone_prefix(event.get("tone", "unclear vocal tone"))

# #         speaker = event.get("speaker", "speaker_unknown")
# #         utterance = event.get("utterance", "")
# #         start = float(event.get("start", 0.0))
# #         end = float(event.get("end", 0.0))
# #         emotion = event.get("emotion", "unknown")

# #         parts.append(
# #             f'[speech] <{speaker}>: "{utterance}" '
# #             f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
# #             f'[tone] {tone}, '
# #             f'[emotion] {emotion}.'
# #         )

# #     return "\n".join(parts)


# # def should_skip_record(record, skip_emotions=None):
# #     if skip_emotions is None:
# #         skip_emotions = {"xxx", "oth", "unknown"}

# #     for event in record.get("events", []):
# #         emotion = str(event.get("emotion", "")).strip().lower()
# #         if emotion in skip_emotions:
# #             return True

# #     return False


# # # =========================
# # # Main pipeline
# # # =========================

# # def enrich_concatenated_iemocap_records(
# #     input_jsonl: Path,
# #     output_jsonl: Path,
# #     audio_root: Path | None = None,

# #     use_flamingo: bool = True,
# #     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

# #     use_tone_extractor_llm: bool = False,
# #     tone_extractor_model_id: str = "Qwen/Qwen2.5-14B-Instruct",

# #     skip_emotions=None,
# #     max_samples: int | None = None,

# #     overwrite_existing_tone: bool = True,
# # ):
# #     output_jsonl.parent.mkdir(parents=True, exist_ok=True)

# #     print(f"Loading records from: {input_jsonl}")
# #     records = read_jsonl(input_jsonl)

# #     if max_samples is not None:
# #         records = records[:max_samples]

# #     print(f"Total records: {len(records)}")

# #     if use_flamingo:
# #         flamingo_model, flamingo_processor = load_flamingo_next(
# #             model_id=flamingo_model_id,
# #         )
# #     else:
# #         flamingo_model, flamingo_processor = None, None

# #     if use_tone_extractor_llm:
# #         model_llm, tokenizer_llm = load_tone_extractor_llm(
# #             model_id=tone_extractor_model_id,
# #         )
# #     else:
# #         model_llm, tokenizer_llm = None, None

# #     num_written = 0
# #     num_missing_audio = 0
# #     num_skipped_emotion = 0
# #     num_flamingo_failed = 0

# #     with output_jsonl.open("w", encoding="utf-8") as f:
# #         for idx, record in enumerate(records):
# #             record_id = record.get("id", f"record_{idx:06d}")

# #             if should_skip_record(record, skip_emotions=skip_emotions):
# #                 num_skipped_emotion += 1
# #                 continue

# #             audio_path = Path(record["audio_path"])

# #             if audio_root is not None and not audio_path.is_absolute():
# #                 audio_path = audio_root / audio_path

# #             if not audio_path.exists():
# #                 print(f"[SKIP] Missing audio: {audio_path}")
# #                 num_missing_audio += 1
# #                 continue

# #             duration = get_audio_duration(audio_path)

# #             events = record.get("events", [])
# #             if not events:
# #                 print(f"[SKIP] No events in record: {record_id}")
# #                 continue

# #             formatting = (
# #                 record.get("concatenated_target_text")
# #                 or record.get("target_text")
# #                 or build_target_text_from_events(events)
# #             )

# #             need_tone = overwrite_existing_tone or any(
# #                 not e.get("tone") for e in events
# #             )

# #             if use_flamingo and need_tone:
# #                 try:
# #                     flamingo_cleaned, flamingo_raw = generate_flamingo_tone(
# #                         audio_path=audio_path,
# #                         model=flamingo_model,
# #                         processor=flamingo_processor,
# #                     )

# #                     if use_tone_extractor_llm and flamingo_raw.strip():
# #                         final_tone_output = extract_tone_with_llm(
# #                             text=flamingo_raw,
# #                             formatting=formatting,
# #                             model_llm=model_llm,
# #                             tokenizer=tokenizer_llm,
# #                         )
# #                     else:
# #                         final_tone_output = flamingo_cleaned

# #                 except Exception as ex:
# #                     print(f"[WARN] Flamingo failed for {record_id}: {ex}")
# #                     num_flamingo_failed += 1
# #                     flamingo_cleaned = "unclear vocal tone"
# #                     flamingo_raw = ""
# #                     final_tone_output = "unclear vocal tone"
# #             else:
# #                 flamingo_cleaned = record.get("tone_flamingo_cleaned", "not generated")
# #                 flamingo_raw = record.get("flamingo_raw", "")
# #                 final_tone_output = "not generated"

# #             # Store global Flamingo/Qwen output only at record level.
# #             # Do not copy it into each event, because it may contain multiple segments.
# #             record["tone_flamingo_cleaned"] = flamingo_cleaned
# #             record["flamingo_raw"] = flamingo_raw
# #             record["tone_final_output"] = final_tone_output

# #             for event in events:
# #                 event["source_audio"] = str(audio_path)

# #                 if duration is not None:
# #                     event["audio_duration"] = round(duration, 3)

# #             record["audio_path"] = str(audio_path)
# #             record["events"] = events
# #             record["num_segments"] = len(events)

# #             # Do not change concatenated_target_text.
# #             # Do not rebuild target_text from overwritten event tones.
# #             record["target_text"] = (
# #                 record.get("target_text")
# #                 or record.get("concatenated_target_text")
# #                 or build_target_text_from_events(events)
# #             )

# #             record["instruction"] = (
# #                 "Describe the timestamped speech, vocal tone, "
# #                 "and affective events in the audio."
# #             )

# #             if duration is not None:
# #                 record["audio_duration"] = round(duration, 3)

# #             f.write(json.dumps(record, ensure_ascii=False) + "\n")
# #             num_written += 1

# #             if num_written % 25 == 0:
# #                 print(f"[OK] Written {num_written} records")

# #     print(f"Saved JSONL: {output_jsonl}")
# #     print(f"Written: {num_written}")
# #     print(f"Missing audio: {num_missing_audio}")
# #     print(f"Skipped because of emotion: {num_skipped_emotion}")
# #     print(f"Flamingo failures: {num_flamingo_failed}")


# # if __name__ == "__main__":
# #     enrich_concatenated_iemocap_records(
# #         input_jsonl=Path(
# #             "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_triple/iemocap_triple_train.jsonl"
# #         ),

# #         output_jsonl=Path(
# #             "./iemocap_triple/iemocap_triple_train_with_tone.jsonl"
# #         ),

# #         # Use this only if audio_path inside JSONL is relative.
# #         audio_root=None,

# #         use_flamingo=True,
# #         flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

# #         use_tone_extractor_llm=True,
# #         tone_extractor_model_id="Qwen/Qwen2.5-14B-Instruct",

# #         skip_emotions={"xxx", "oth", "unknown"},

# #         max_samples=None,

# #         overwrite_existing_tone=True,
# #     )

# from pathlib import Path
# import json
# import re

# import torch
# import soundfile as sf

# from transformers import AutoTokenizer, AutoModelForCausalLM


# # =========================
# # Generic helpers
# # =========================

# def make_safe_id(x: str) -> str:
#     x = str(x)
#     x = Path(x).stem
#     x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
#     return x


# def strip_tone_prefix(tone: str) -> str:
#     tone = re.sub(r"^\[tone\]\s*:?", "", str(tone), flags=re.IGNORECASE).strip()
#     tone = re.sub(r"^tone\s*:?", "", tone, flags=re.IGNORECASE).strip()
#     return tone


# def read_jsonl(path: Path):
#     records = []
#     with path.open("r", encoding="utf-8") as f:
#         for line in f:
#             line = line.strip()
#             if line:
#                 records.append(json.loads(line))
#     return records


# def get_audio_duration(audio_path: Path):
#     try:
#         info = sf.info(str(audio_path))
#         return float(info.frames) / float(info.samplerate)
#     except Exception:
#         return None


# # =========================
# # Flamingo Next Think
# # =========================

# def load_flamingo_next(
#     model_id: str = "nvidia/audio-flamingo-next-think-hf",
#     dtype=torch.bfloat16,
# ):
#     from transformers import AutoModel, AutoProcessor

#     processor = AutoProcessor.from_pretrained(model_id)

#     model = AutoModel.from_pretrained(
#         model_id,
#         torch_dtype=dtype,
#         device_map="auto",
#     )

#     model.eval()
#     return model, processor


# def extract_final_answer(text: str) -> str:
#     text = text.strip()

#     text = re.sub(
#         r"<think>.*?</think>",
#         "",
#         text,
#         flags=re.DOTALL,
#     ).strip()

#     patterns = [
#         r"Final answer\s*:\s*(.*)",
#         r"Final\s*:\s*(.*)",
#         r"Answer\s*:\s*(.*)",
#         r"Output\s*:\s*(.*)",
#     ]

#     for p in patterns:
#         m = re.search(p, text, flags=re.IGNORECASE | re.DOTALL)
#         if m:
#             text = m.group(1).strip()
#             break

#     return " ".join(text.split())


# def clean_tone_description(text: str) -> str:
#     text = extract_final_answer(text)

#     text = re.sub(r"^\[tone\]\s*:?", "", text, flags=re.IGNORECASE).strip()
#     text = re.sub(r"^tone\s*:?", "", text, flags=re.IGNORECASE).strip()

#     text = text.strip(" .,\n\t")

#     if not text:
#         text = "unclear vocal tone"

#     return text


# def clean_full_target_text(text: str) -> str:
#     """
#     Clean Qwen output when the expected output is a full multi-event target text,
#     not a single tone phrase.
#     """
#     text = extract_final_answer(text)
#     text = str(text).strip()

#     # Remove common markdown fences if Qwen wraps the answer.
#     text = re.sub(r"^```(?:text|json|python)?\s*", "", text, flags=re.IGNORECASE).strip()
#     text = re.sub(r"\s*```$", "", text).strip()

#     return text


# def count_speech_entries(text: str) -> int:
#     return len(re.findall(r"\[speech\]", str(text), flags=re.IGNORECASE))


# def build_event_context(events):
#     lines = []

#     for e in events:
#         speaker = e.get("speaker", "speaker_unknown")
#         utterance = e.get("utterance", "")
#         start = float(e.get("start", 0.0))
#         end = float(e.get("end", 0.0))

#         lines.append(
#             f'<{speaker}> [speech]: "{utterance}" '
#             f'from <|{start:.2f}|>s to <|{end:.2f}|>s'
#         )

#     return "\n".join(lines)


# @torch.inference_mode()
# def generate_flamingo_tone(
#     audio_path: Path,
#     model,
#     processor,
#     max_new_tokens: int = 8192,
# ):
#     prompt = (
#         "Reason step by step with timestamps before answering each segment. "
#         "For each segment, first say what the speakers said, then describe each speaker's vocal tone."
#         "The segments are not related. "
#         "Focus on the audio and do not infer or mention the emotion label. "
#         "Mention audible affective cues such as pitch, loudness, speaking rate, pauses, tension, laughter, "
#         "sighing, crying, shouting, whispering, breathiness, or uncertainty if audible. "
#         "For each speaker, follow the following format: "
#         "<speaker> [speech]: transcript,  [tone]: description."
#     )

#     conversation = [
#         {
#             "role": "user",
#             "content": [
#                 {"type": "text", "text": prompt},
#                 {"type": "audio", "path": str(audio_path)},
#             ],
#         }
#     ]

#     batch = processor.apply_chat_template(
#         conversation,
#         tokenize=True,
#         return_dict=True,
#     ).to(model.device)

#     if "input_features" in batch:
#         batch["input_features"] = batch["input_features"].to(model.dtype)

#     generated = model.generate(
#         **batch,
#         max_new_tokens=max_new_tokens,
#         repetition_penalty=1.2,
#     )

#     prompt_len = batch["input_ids"].shape[1]
#     completion = generated[:, prompt_len:]

#     output = processor.batch_decode(
#         completion,
#         skip_special_tokens=True,
#         clean_up_tokenization_spaces=False,
#     )[0]

#     tone = clean_tone_description(output)
#     return tone, output


# # =========================
# # Optional Qwen tone cleaner
# # =========================

# def load_tone_extractor_llm(
#     model_id: str = "Qwen/Qwen2.5-14B-Instruct",
#     dtype=torch.bfloat16,
# ):
#     tokenizer = AutoTokenizer.from_pretrained(model_id)

#     model_llm = AutoModelForCausalLM.from_pretrained(
#         model_id,
#         torch_dtype=dtype,
#         device_map="auto",
#     ).eval()

#     return model_llm, tokenizer


# @torch.inference_mode()
# def extract_tone_with_llm(
#     text: str,
#     model_llm,
#     formatting,
#     tokenizer,
#     max_new_tokens: int = 1024,
# ):
#     prompt = f"""
# You are a tone and emotion recognition expert.

# Task:
# Extract the full tone description of each segment in the input text and fill the [tone] <fill tone> slots in the required format.

# Rules:
# - Return the in the required format.
# - Keep every [speech], timestamp, speaker tags, and [emotion] exactly unchanged.
# - Replace each [tone] <fill tone> with vocal-tone description extracted from the input, be descreptive mention affective cues such as pitch, loudness, speaking rate, pauses, tension, laughter, sighing, crying, shouting, whispering, breathiness, or uncertainty if present.
# - Do not add new speech.
# - Do not infer or change emotion labels.
# - Do not add extra explanations before or after the formatted output.
# - Do not add details not present in the input text.

# Required final format:
# {formatting}

# Input:
# {text}

# Output:
# """.strip()

#     messages = [{"role": "user", "content": prompt}]

#     formatted_prompt = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True,
#     )

#     inputs = tokenizer(
#         formatted_prompt,
#         return_tensors="pt",
#     ).to(model_llm.device)

#     output = model_llm.generate(
#         **inputs,
#         max_new_tokens=max_new_tokens,
#         do_sample=False,
#     )

#     completion = output[:, inputs["input_ids"].shape[1]:]

#     decoded = tokenizer.decode(
#         completion[0],
#         skip_special_tokens=True,
#     )
#     return clean_full_target_text(decoded)


# # =========================
# # Target formatting
# # =========================

# def build_target_text_from_events(events):
#     parts = []

#     for event in events:
#         tone = strip_tone_prefix(event.get("tone", "unclear vocal tone"))

#         speaker = event.get("speaker", "speaker_unknown")
#         utterance = event.get("utterance", "")
#         start = float(event.get("start", 0.0))
#         end = float(event.get("end", 0.0))
#         emotion = event.get("emotion", "unknown")

#         parts.append(
#             f'[speech] <{speaker}>: "{utterance}" '
#             f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
#             f'[tone] {tone}, '
#             f'[emotion] {emotion}.'
#         )

#     return "\n".join(parts)


# def build_blank_tone_formatting_from_events(events):
#     """
#     Build the required Qwen output format with speech, timestamps, and emotions fixed,
#     but with blank tone slots.

#     This prevents Qwen from copying old event-level tones from the existing target text.
#     """
#     parts = []

#     for event in events:
#         speaker = event.get("speaker", "speaker_unknown")
#         utterance = event.get("utterance", "")
#         start = float(event.get("start", 0.0))
#         end = float(event.get("end", 0.0))
#         emotion = event.get("emotion", "unknown")

#         parts.append(
#             f'[speech] <{speaker}>: "{utterance}" '
#             f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
#             f'[tone] <fill tone>, '
#             f'[emotion] {emotion}.'
#         )

#     return "\n".join(parts)


# def should_skip_record(record, skip_emotions=None):
#     if skip_emotions is None:
#         skip_emotions = {"xxx", "oth", "unknown"}

#     for event in record.get("events", []):
#         emotion = str(event.get("emotion", "")).strip().lower()
#         if emotion in skip_emotions:
#             return True

#     return False


# # =========================
# # Main pipeline
# # =========================

# def enrich_concatenated_iemocap_records(
#     input_jsonl: Path,
#     output_jsonl: Path,
#     audio_root: Path | None = None,

#     use_flamingo: bool = True,
#     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

#     use_tone_extractor_llm: bool = False,
#     tone_extractor_model_id: str = "Qwen/Qwen2.5-14B-Instruct",

#     skip_emotions=None,
#     max_samples: int | None = None,

#     overwrite_existing_tone: bool = True,
# ):
#     output_jsonl.parent.mkdir(parents=True, exist_ok=True)

#     print(f"Loading records from: {input_jsonl}")
#     records = read_jsonl(input_jsonl)

#     if max_samples is not None:
#         records = records[:max_samples]

#     print(f"Total records: {len(records)}")

#     if use_flamingo:
#         flamingo_model, flamingo_processor = load_flamingo_next(
#             model_id=flamingo_model_id,
#         )
#     else:
#         flamingo_model, flamingo_processor = None, None

#     if use_tone_extractor_llm:
#         model_llm, tokenizer_llm = load_tone_extractor_llm(
#             model_id=tone_extractor_model_id,
#         )
#     else:
#         model_llm, tokenizer_llm = None, None

#     num_written = 0
#     num_missing_audio = 0
#     num_skipped_emotion = 0
#     num_flamingo_failed = 0

#     with output_jsonl.open("w", encoding="utf-8") as f:
#         for idx, record in enumerate(records):
#             record_id = record.get("id", f"record_{idx:06d}")

#             if should_skip_record(record, skip_emotions=skip_emotions):
#                 num_skipped_emotion += 1
#                 continue

#             audio_path = Path(record["audio_path"])

#             if audio_root is not None and not audio_path.is_absolute():
#                 audio_path = audio_root / audio_path

#             if not audio_path.exists():
#                 print(f"[SKIP] Missing audio: {audio_path}")
#                 num_missing_audio += 1
#                 continue

#             duration = get_audio_duration(audio_path)

#             events = record.get("events", [])
#             if not events:
#                 print(f"[SKIP] No events in record: {record_id}")
#                 continue

#             # Use a blank-tone template for Qwen, not the existing target text,
#             # because the existing target text may contain old event-level tones.
#             formatting = build_blank_tone_formatting_from_events(events)
#             record["blank_tone_formatting"] = formatting

#             need_tone = overwrite_existing_tone or any(
#                 not e.get("tone") for e in events
#             )

#             if use_flamingo and need_tone:
#                 try:
#                     flamingo_cleaned, flamingo_raw = generate_flamingo_tone(
#                         audio_path=audio_path,
#                         model=flamingo_model,
#                         processor=flamingo_processor,
#                     )

#                     if use_tone_extractor_llm and flamingo_raw.strip():
#                         final_tone_output = extract_tone_with_llm(
#                             text=flamingo_raw,
#                             formatting=formatting,
#                             model_llm=model_llm,
#                             tokenizer=tokenizer_llm,
#                         )
#                     else:
#                         final_tone_output = flamingo_cleaned

#                 except Exception as ex:
#                     print(f"[WARN] Flamingo failed for {record_id}: {ex}")
#                     num_flamingo_failed += 1
#                     flamingo_cleaned = "unclear vocal tone"
#                     flamingo_raw = ""
#                     final_tone_output = "unclear vocal tone"
#             else:
#                 flamingo_cleaned = record.get("tone_flamingo_cleaned", "not generated")
#                 flamingo_raw = record.get("flamingo_raw", "")
#                 final_tone_output = "not generated"

#             # Store global Flamingo/Qwen output only at record level.
#             # Do not copy it into each event, because it may contain multiple segments.
#             record["tone_flamingo_cleaned"] = flamingo_cleaned
#             record["flamingo_raw"] = flamingo_raw
#             record["tone_final_output"] = final_tone_output

#             for event in events:
#                 event["source_audio"] = str(audio_path)

#                 if duration is not None:
#                     event["audio_duration"] = round(duration, 3)

#             record["audio_path"] = str(audio_path)
#             record["events"] = events
#             record["num_segments"] = len(events)
#             record["event_tones_are_not_updated"] = True

#             # Keep the old target for audit, then store the Qwen-cleaned formatted
#             # concatenated target text as the final training target only if it is complete.
#             record["target_text_before_tone_enrichment"] = (
#                 record.get("target_text")
#                 or record.get("concatenated_target_text")
#                 or build_target_text_from_events(events)
#             )

#             expected_segments = len(events)
#             actual_segments = count_speech_entries(final_tone_output)

#             record["tone_enrichment_expected_segments"] = expected_segments
#             record["tone_enrichment_actual_segments"] = actual_segments

#             if (
#                 final_tone_output
#                 and final_tone_output not in {"not generated", "unclear vocal tone"}
#                 and actual_segments == expected_segments
#             ):
#                 record["target_text"] = final_tone_output
#                 # record["concatenated_target_text"] = final_tone_output
#                 record["tone_enrichment_status"] = "success"
#             else:
#                 record["target_text"] = record["target_text_before_tone_enrichment"]
#                 record["concatenated_target_text"] = record["target_text_before_tone_enrichment"]

#                 if final_tone_output in {"not generated", "unclear vocal tone"}:
#                     record["tone_enrichment_status"] = "failed_no_valid_tone_output"
#                 elif actual_segments != expected_segments:
#                     record["tone_enrichment_status"] = "failed_segment_count_mismatch"
#                 else:
#                     record["tone_enrichment_status"] = "failed_unknown"

#             record["instruction"] = (
#                 "Describe the timestamped speech, vocal tone, "
#                 "and affective events in the audio."
#             )

#             if duration is not None:
#                 record["audio_duration"] = round(duration, 3)

#             f.write(json.dumps(record, ensure_ascii=False) + "\n")
#             num_written += 1

#             if num_written % 25 == 0:
#                 print(f"[OK] Written {num_written} records")

#     print(f"Saved JSONL: {output_jsonl}")
#     print(f"Written: {num_written}")
#     print(f"Missing audio: {num_missing_audio}")
#     print(f"Skipped because of emotion: {num_skipped_emotion}")
#     print(f"Flamingo failures: {num_flamingo_failed}")


# if __name__ == "__main__":
#     enrich_concatenated_iemocap_records(
#         input_jsonl=Path(
#             "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/iemocap_triple/iemocap_triple_train2.jsonl"
#         ),

#         output_jsonl=Path(
#             "./iemocap_triple/iemocap_triple_train_final.jsonl"
#         ),

#         # Use this only if audio_path inside JSONL is relative.
#         audio_root=None,

#         use_flamingo=True,
#         flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

#         use_tone_extractor_llm=True,
#         tone_extractor_model_id="Qwen/Qwen2.5-14B-Instruct",

#         skip_emotions={"xxx", "oth", "unknown"},

#         max_samples=None,

#         overwrite_existing_tone=True,
#     )

from pathlib import Path
import json
import re
import math

import numpy as np
import torch
import soundfile as sf

from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# Generic helpers
# =========================

def make_safe_id(x: str) -> str:
    x = str(x)
    x = Path(x).stem
    x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
    return x


def strip_tone_prefix(tone: str) -> str:
    tone = re.sub(r"^\[tone\]\s*:?,?", "", str(tone), flags=re.IGNORECASE).strip()
    tone = re.sub(r"^tone\s*:?,?", "", tone, flags=re.IGNORECASE).strip()
    return tone


def safe_float(x, default=0.0):
    try:
        if x is None:
            return default
        x = float(x)
        if math.isnan(x) or math.isinf(x):
            return default
        return x
    except Exception:
        return default


def read_jsonl(path: Path):
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def get_audio_duration(audio_path: Path):
    try:
        info = sf.info(str(audio_path))
        return float(info.frames) / float(info.samplerate)
    except Exception:
        return None


def resolve_audio_path(audio_path, audio_root: Path | None = None) -> Path:
    audio_path = Path(str(audio_path))
    if audio_root is not None and not audio_path.is_absolute():
        audio_path = Path(audio_root) / audio_path
    return audio_path


def cleanup_cuda():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


# =========================
# Optional Praat / Parselmouth features
# =========================

def summarize_level(value, low_thr, high_thr, low_text, mid_text, high_text):
    if value < low_thr:
        return low_text
    if value > high_thr:
        return high_text
    return mid_text


def extract_parselmouth_features(
    wav_path: Path,
    pitch_floor: float = 75.0,
    pitch_ceiling: float = 500.0,
):
    """
    Extract utterance-level acoustic features for debug/audit.

    This is intentionally optional at runtime: if parselmouth is missing or fails,
    the caller should catch the exception and continue.
    """
    import parselmouth

    snd = parselmouth.Sound(str(wav_path))
    duration = safe_float(snd.get_total_duration(), 0.0)

    pitch = snd.to_pitch(
        pitch_floor=pitch_floor,
        pitch_ceiling=pitch_ceiling,
    )
    pitch_values = pitch.selected_array["frequency"]
    pitch_values = pitch_values[pitch_values > 0]

    if len(pitch_values) > 0:
        pitch_mean = safe_float(np.mean(pitch_values), 0.0)
        pitch_std = safe_float(np.std(pitch_values), 0.0)
        pitch_min = safe_float(np.min(pitch_values), 0.0)
        pitch_max = safe_float(np.max(pitch_values), 0.0)
        pitch_range = pitch_max - pitch_min
    else:
        pitch_mean = pitch_std = pitch_min = pitch_max = pitch_range = 0.0

    intensity_obj = snd.to_intensity()
    intensity_values = intensity_obj.values[0]
    intensity_values = intensity_values[np.isfinite(intensity_values)]

    if len(intensity_values) > 0:
        intensity_mean = safe_float(np.mean(intensity_values), 0.0)
        intensity_std = safe_float(np.std(intensity_values), 0.0)
        intensity_min = safe_float(np.min(intensity_values), 0.0)
        intensity_max = safe_float(np.max(intensity_values), 0.0)
        intensity_range = intensity_max - intensity_min
    else:
        intensity_mean = intensity_std = intensity_min = intensity_max = intensity_range = 0.0

    try:
        point_process = parselmouth.praat.call(
            snd, "To PointProcess (periodic, cc)", pitch_floor, pitch_ceiling
        )
        jitter_local = safe_float(
            parselmouth.praat.call(
                point_process,
                "Get jitter (local)",
                0, 0, pitch_floor, pitch_ceiling, 1.3,
            ),
            0.0,
        )
        shimmer_local = safe_float(
            parselmouth.praat.call(
                [snd, point_process],
                "Get shimmer (local)",
                0, 0, pitch_floor, pitch_ceiling, 1.3, 1.6,
            ),
            0.0,
        )
    except Exception:
        jitter_local = 0.0
        shimmer_local = 0.0

    try:
        harmonicity = snd.to_harmonicity_cc()
        hnr_mean = safe_float(parselmouth.praat.call(harmonicity, "Get mean", 0, 0), 0.0)
    except Exception:
        hnr_mean = 0.0

    features = {
        "duration_sec": round(duration, 3),
        "pitch_mean_hz": round(pitch_mean, 3),
        "pitch_std_hz": round(pitch_std, 3),
        "pitch_min_hz": round(pitch_min, 3),
        "pitch_max_hz": round(pitch_max, 3),
        "pitch_range_hz": round(pitch_range, 3),
        "intensity_mean_db": round(intensity_mean, 3),
        "intensity_std_db": round(intensity_std, 3),
        "intensity_min_db": round(intensity_min, 3),
        "intensity_max_db": round(intensity_max, 3),
        "intensity_range_db": round(intensity_range, 3),
        "jitter_local": round(jitter_local, 6),
        "shimmer_local": round(shimmer_local, 6),
        "hnr_mean_db": round(hnr_mean, 3),
    }

    summary_parts = []

    if pitch_mean > 0:
        summary_parts.append(
            f"average pitch {pitch_mean:.1f} Hz with variation {pitch_std:.1f} Hz and range {pitch_range:.1f} Hz"
        )
        summary_parts.append(
            summarize_level(
                pitch_range,
                40.0,
                120.0,
                "relatively narrow pitch range",
                "moderate pitch variation",
                "wide pitch variation",
            )
        )
    else:
        summary_parts.append("pitch could not be reliably estimated")

    if intensity_mean > 0:
        summary_parts.append(
            f"average intensity {intensity_mean:.1f} dB with variation {intensity_std:.1f} dB"
        )
        summary_parts.append(
            summarize_level(
                intensity_range,
                8.0,
                20.0,
                "fairly steady loudness",
                "moderate loudness variation",
                "strong loudness variation",
            )
        )
    else:
        summary_parts.append("intensity could not be reliably estimated")

    summary_parts.append(
        summarize_level(
            jitter_local,
            0.01,
            0.03,
            "stable phonation",
            "some irregular pitch perturbation",
            "high pitch perturbation",
        )
    )

    summary_parts.append(
        summarize_level(
            shimmer_local,
            0.03,
            0.08,
            "stable amplitude",
            "some amplitude instability",
            "high amplitude instability",
        )
    )

    summary_parts.append(
        summarize_level(
            hnr_mean,
            10.0,
            20.0,
            "rather noisy or breathy voice quality",
            "moderately clear voice quality",
            "clear harmonic voice quality",
        )
    )

    acoustic_summary = "; ".join(summary_parts)
    return features, acoustic_summary


# =========================
# Flamingo Next Think
# =========================

def load_flamingo_next(
    model_id: str = "nvidia/audio-flamingo-next-think-hf",
    dtype=torch.bfloat16,
):
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)

    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
    )

    model.eval()
    return model, processor


def extract_final_answer(text: str) -> str:
    text = str(text or "").strip()

    text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL,
    ).strip()

    patterns = [
        r"Final answer\s*:\s*(.*)",
        r"Final\s*:\s*(.*)",
        r"Answer\s*:\s*(.*)",
        r"Output\s*:\s*(.*)",
    ]

    for p in patterns:
        m = re.search(p, text, flags=re.IGNORECASE | re.DOTALL)
        if m:
            text = m.group(1).strip()
            break

    return " ".join(text.split())


def clean_tone_description(text: str) -> str:
    text = extract_final_answer(text)

    text = re.sub(r"^\[tone\]\s*:?,?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^tone\s*:?,?", "", text, flags=re.IGNORECASE).strip()

    # Remove timestamp artifacts if Flamingo puts them in the answer.
    text = re.sub(
        r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"<\|[\d.]+\|>s?", "", text)

    text = text.strip(" .,\n\t")

    if not text:
        text = "unclear vocal tone"

    return text


def clean_full_target_text(text: str) -> str:
    """
    Clean Qwen output when the expected output is a full multi-event target text.
    """
    text = extract_final_answer(text)
    text = str(text).strip()

    text = re.sub(r"^```(?:text|json|python)?\s*", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"\s*```$", "", text).strip()

    return text


def count_speech_entries(text: str) -> int:
    return len(re.findall(r"\[speech\]", str(text), flags=re.IGNORECASE))


@torch.inference_mode()
def generate_flamingo_tone(
    audio_path: Path,
    model,
    processor,
    max_new_tokens: int = 8192,
):
    prompt = (
        "Reason step by step with timestamps before answering each segment. "
        "The audio contains multiple independent concatenated segments. "
        "For each segment, first say what the speaker said, then describe the speaker's vocal tone. "
        "The segments are not related. "
        "Focus on the audio and do not infer or mention the emotion label. "
        "Mention audible affective cues such as pitch, loudness, speaking rate, pauses, tension, laughter, "
        "sighing, crying, shouting, whispering, breathiness, hesitation, trembling, vocal strain, or uncertainty if audible. "
        "Focus on how the words are spoken, not just what is spoken. "
        "Be descriptive but do not add details not supported by the audio. "
        "For each speaker or segment, follow the following format: "
        "<speaker> [speech]: transcript, [tone]: description."
    )

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "audio", "path": str(audio_path)},
            ],
        }
    ]

    batch = processor.apply_chat_template(
        conversation,
        tokenize=True,
        return_dict=True,
    ).to(model.device)

    if "input_features" in batch:
        batch["input_features"] = batch["input_features"].to(model.dtype)

    generated = model.generate(
        **batch,
        max_new_tokens=max_new_tokens,
        repetition_penalty=1.2,
    )

    prompt_len = batch["input_ids"].shape[1]
    completion = generated[:, prompt_len:]

    output = processor.batch_decode(
        completion,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    tone = clean_tone_description(output)
    return tone, output


# =========================
# Qwen extraction utilities
# =========================

def load_tone_extractor_llm(
    model_id: str = "Qwen/Qwen3-14B",
    dtype=torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model_llm = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="cuda" if torch.cuda.is_available() else "auto",
    ).eval()

    return model_llm, tokenizer


def _extract_first_json_object(text: str):
    """
    Extract the first valid JSON object from a model output.
    Handles outputs with extra text, markdown fences, or Qwen thinking text.
    """
    text = str(text or "").strip()

    text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text.strip()).strip()

    decoder = json.JSONDecoder()

    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    return None


def _normalize_extracted_field(x) -> str:
    if x is None:
        return ""
    x = str(x).strip()
    x = re.sub(r"\s+", " ", x)
    return x.strip()


def _normalize_optional_timestamp(x):
    """
    Normalize a model-extracted timestamp to a float in seconds, or None.

    Handles values such as 1.23, "1.23", "<|1.23|>s", "1.23s",
    and JSON null/empty strings. These timestamps are audit-only.
    """
    if x is None:
        return None

    if isinstance(x, (int, float)):
        value = safe_float(x, None)
        return round(value, 3) if value is not None else None

    s = str(x).strip()
    if not s or s.lower() in {"none", "null", "na", "n/a", "unknown"}:
        return None

    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None

    value = safe_float(m.group(0), None)
    return round(value, 3) if value is not None else None


def is_wrong_tone_output(tone: str) -> bool:
    """
    True only when the Qwen extractor explicitly outputs wrong tone.
    This is intentionally strict so normal descriptions containing the words
    wrong/tone are not skipped accidentally.
    """
    x = strip_tone_prefix(str(tone or "")).strip().lower()
    x = re.sub(r"[\s\.!,;:]+$", "", x).strip()
    return x == "wrong tone"


def get_single_utterance_fallback_tone(event: dict) -> str:
    """
    Return the tone that came from the original/single-utterance sample.

    In most triple records this is simply event["tone"] before Qwen overwrites it.
    The extra keys make the fallback robust if the triple builder stored the
    single-utterance tone under a more explicit name.
    """
    candidate_keys = [
        "single_utterance_tone",
        "single_sample_tone",
        "source_single_tone",
        "tone_single_utterance",
        "original_tone",
        "source_tone",
        "tone",
    ]

    for key in candidate_keys:
        tone = strip_tone_prefix(event.get(key, ""))
        if tone and not is_wrong_tone_output(tone) and tone.lower() not in {"not generated", "unclear vocal tone"}:
            return tone

    # Last resort: keep the target valid rather than skipping the whole triple.
    return "unclear vocal tone"


def build_event_context(events):
    lines = []

    for i, e in enumerate(events):
        speaker = e.get("speaker", "speaker_unknown")
        utterance = e.get("utterance", "")
        start = safe_float(e.get("start", 0.0), 0.0)
        end = safe_float(e.get("end", 0.0), 0.0)
        emotion = e.get("emotion", "unknown")

        lines.append(
            f'Event {i}: speaker=<{speaker}>, emotion={emotion}, '
            f'timestamp=<|{start:.2f}|>s to <|{end:.2f}|>s, '
            f'gold_utterance="{utterance}"'
        )

    return "\n".join(lines)


@torch.inference_mode()
def extract_event_speech_tone_from_flamingo_raw_with_qwen(
    flamingo_raw: str,
    events: list[dict],
    model,
    tokenizer,
    max_new_tokens: int = 2048,
):
    """
    Extract one speech/tone/timestamp tuple per concatenated event from a single Flamingo raw output.

    The extracted speech and timestamps are saved only for audit. The final target
    keeps the gold utterance, timestamp, speaker tag, and emotion from the input events.
    """
    flamingo_raw = str(flamingo_raw or "").strip()
    num_events = len(events)

    if not flamingo_raw:
        return {
            "events": [],
            "ok": False,
            "reason": "empty_flamingo_raw",
            "qwen_raw": "",
        }

    system_prompt = (
        "You are an affective and emotionally aware extraction model. "
        "Do not invent missing tone or speech. "
        "Return only valid JSON."
    )

    user_prompt = f"""
Extract the spoken speech and vocal tone for each concatenated event from the Flamingo output below.

Return ONLY valid JSON with exactly this structure:
{{
  "events": [
    {{"index": 0, "speech": "...", "start": 0.00, "end": 1.23, "tone": "..."}}
  ]
}}

Rules:
- Produce exactly {num_events} event objects, with indices 0 to {num_events - 1}, in order.
- Use the full Flamingo text, including any <think> trace.
- Use the event metadata below to align Flamingo's descriptions to the correct event.
- The speech field is for audit only; extract the transcript/spoken words if present.
- The start and end fields are audit-only timestamps in seconds extracted from Flamingo if Flamingo explicitly provides them.
- If Flamingo does not provide clear timestamps for an event, set that event's start and end to null.
- Do not invent timestamps; do not use the event metadata timestamps as extracted timestamps unless the Flamingo text itself supports them.
- The final training target will keep the original event timestamps, not these Qwen-extracted timestamps.
- The tone should summarize vocal/acoustic delivery, not semantic content.
- Each tone should be one or two concise sentences, strictly around 10 to 30 words in total.
- Mention emotional/acoustic cues only if supported: pitch, loudness, pace, pauses, tension, laughter, sighing, crying, shouting, whispering, breathiness, hesitation, trembling, or vocal strain.
- Do not change the event order.
- Do not add unnecessary explanation or preamble.
- Do not add details not supported by the Flamingo text.
- If an event's tone is clearly inconsistent with that event's given emotion, output "wrong tone" as that event's tone.
- If no usable tone evidence exists for an event, output an empty string for that event's tone.

Event metadata:
{build_event_context(events)}

Flamingo text:
{flamingo_raw}
""".strip()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    # Qwen3 supports enable_thinking=True in recent Transformers versions.
    # The fallback keeps the script compatible with older tokenizer wrappers.
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    model_inputs = tokenizer(
        [text],
        return_tensors="pt",
    )

    model_inputs = {
        k: v.to(model.device)
        for k, v in model_inputs.items()
    }

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
    )

    completion_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs["input_ids"], generated_ids)
    ]

    qwen_raw = tokenizer.batch_decode(
        completion_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    obj = _extract_first_json_object(qwen_raw)

    if not isinstance(obj, dict):
        return {
            "events": [],
            "ok": False,
            "reason": "qwen_output_not_valid_json",
            "qwen_raw": qwen_raw,
        }

    extracted_events = obj.get("events", [])
    if not isinstance(extracted_events, list):
        return {
            "events": [],
            "ok": False,
            "reason": "qwen_events_not_list",
            "qwen_raw": qwen_raw,
        }

    normalized = []
    for i, item in enumerate(extracted_events):
        if not isinstance(item, dict):
            item = {}
        raw_index = item.get("index", i)
        try:
            index = int(raw_index)
        except Exception:
            index = i

        normalized.append({
            "index": index,
            "speech": _normalize_extracted_field(item.get("speech", "")),
            "start": _normalize_optional_timestamp(
                item.get("start", item.get("timestamp_start", item.get("speech_start", None)))
            ),
            "end": _normalize_optional_timestamp(
                item.get("end", item.get("timestamp_end", item.get("speech_end", None)))
            ),
            "tone": _normalize_extracted_field(item.get("tone", "")),
        })

    if len(normalized) != num_events:
        return {
            "events": normalized,
            "ok": False,
            "reason": "qwen_event_count_mismatch",
            "qwen_raw": qwen_raw,
            "expected_events": num_events,
            "actual_events": len(normalized),
        }

    # Reorder by index if Qwen returned valid unique indices; otherwise keep output order.
    indices = [e.get("index") for e in normalized]
    if sorted(indices) == list(range(num_events)):
        normalized = sorted(normalized, key=lambda x: x["index"])
    else:
        for i, item in enumerate(normalized):
            item["index"] = i

    return {
        "events": normalized,
        "ok": True,
        "reason": "ok",
        "qwen_raw": qwen_raw,
    }


# =========================
# Target formatting
# =========================

def build_target_text_from_events(events):
    parts = []

    for event in events:
        tone = strip_tone_prefix(event.get("tone", "unclear vocal tone"))
        if not tone:
            tone = "unclear vocal tone"

        speaker = event.get("speaker", "speaker_unknown")
        utterance = event.get("utterance", "")
        start = safe_float(event.get("start", 0.0), 0.0)
        end = safe_float(event.get("end", 0.0), 0.0)
        emotion = event.get("emotion", "unknown")

        parts.append(
            f'[speech] <{speaker}>: "{utterance}" '
            f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
            f'[tone] {tone}, '
            f'[emotion] {emotion}.'
        )

    return "\n".join(parts)


def build_blank_tone_formatting_from_events(events):
    """
    Build the required final target format with speech, timestamps, and emotions fixed,
    but with blank tone slots.
    """
    parts = []

    for event in events:
        speaker = event.get("speaker", "speaker_unknown")
        utterance = event.get("utterance", "")
        start = safe_float(event.get("start", 0.0), 0.0)
        end = safe_float(event.get("end", 0.0), 0.0)
        emotion = event.get("emotion", "unknown")

        parts.append(
            f'[speech] <{speaker}>: "{utterance}" '
            f'from <|{start:.2f}|>s to <|{end:.2f}|>s, '
            f'[tone] <fill tone>, '
            f'[emotion] {emotion}.'
        )

    return "\n".join(parts)


def should_skip_record(record, skip_emotions=None):
    if skip_emotions is None:
        skip_emotions = {"xxx", "oth", "unknown"}

    for event in record.get("events", []):
        emotion = str(event.get("emotion", "")).strip().lower()
        if emotion in skip_emotions:
            return True

    return False


def write_skipped_record(fskip, record, reason, extra=None):
    out = {
        "id": record.get("id"),
        "dataset": record.get("dataset", "IEMOCAP"),
        "split": record.get("split"),
        "audio_path": record.get("audio_path"),
        "num_segments": len(record.get("events", [])),
        "events": record.get("events", []),
        "skip_reason": reason,
    }
    if extra is not None:
        out["debug"] = extra
    fskip.write(json.dumps(out, ensure_ascii=False) + "\n")


def select_existing_concatenated_target_text(
    record: dict,
    events: list[dict],
    target_keys=("target_text", "concatenated_target_text", "target_text_before_tone_enrichment"),
    allow_build_from_events: bool = True,
):
    """
    Select an already-created concatenated target from the input record.

    This is used when use_concatenated_samples_directly=True. In that mode,
    the script does not ask Flamingo/Qwen to rewrite tones. It simply preserves
    the concatenated target that was created by the triple-sample builder.

    If no existing target text is found and allow_build_from_events=True, the
    function falls back to rebuilding a target from the event metadata/tone fields.
    """
    for key in target_keys:
        value = record.get(key, "")
        if isinstance(value, str) and value.strip():
            return value.strip(), key

    if allow_build_from_events:
        return build_target_text_from_events(events), "built_from_events"

    return "", "missing"


# =========================
# Main pipeline
# =========================

def enrich_concatenated_iemocap_records(
    input_jsonl: Path,
    output_jsonl: Path,
    audio_root: Path | None = None,

    use_flamingo: bool = True,
    flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

    use_tone_extractor_llm: bool = True,
    tone_extractor_model_id: str = "Qwen/Qwen3-14B",

    flamingo_max_new_tokens: int = 8192,
    qwen_max_new_tokens: int = 2048,

    use_parselmouth_features: bool = True,
    skip_emotions=None,
    max_samples: int | None = None,

    overwrite_existing_tone: bool = True,
    skip_wrong_tone: bool = False,
    wrong_tone_fallback_to_single_utterance: bool = True,

    # If True, bypass Flamingo/Qwen tone enrichment and use the already-created
    # concatenated target_text / concatenated_target_text directly from input.
    use_concatenated_samples_directly: bool = False,
    direct_concatenated_target_keys=("target_text", "concatenated_target_text"),
    allow_build_target_when_direct_missing: bool = True,
):
    """
    Enrich three-concatenated IEMOCAP records with vocal tone descriptions.

    Main updates compared with the older triple script:
    - Flamingo is run first over all records.
    - Qwen is loaded only after Flamingo is offloaded.
    - Qwen returns strict JSON with one speech/tone/timestamp tuple per event.
    - Final target_text is rebuilt from fixed event metadata, not copied from Qwen.
    - Qwen extracted speech/tone is stored for audit.
    - Wrong-tone outputs default to the original/single-utterance event tone,
      instead of skipping the whole concatenated sample.
    - Set wrong_tone_fallback_to_single_utterance=False and skip_wrong_tone=True
      to recover the old skip behavior.
    - Set use_concatenated_samples_directly=True to bypass Flamingo/Qwen and
      preserve the already-created concatenated target_text from the input JSONL.
    """
    input_jsonl = Path(input_jsonl)
    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    skipped_jsonl = output_jsonl.with_name(output_jsonl.stem + "_skipped.jsonl")
    wrong_tone_jsonl = output_jsonl.with_name(output_jsonl.stem + "_wrong_tone_skipped.jsonl")
    debug_jsonl = output_jsonl.with_name(output_jsonl.stem + "_debug.jsonl")

    print(f"Loading records from: {input_jsonl}")
    records = read_jsonl(input_jsonl)

    if max_samples is not None:
        records = records[:max_samples]

    print(f"Total records: {len(records)}")

    flamingo_model, flamingo_processor = None, None
    model_llm, tokenizer_llm = None, None

    stats = {
        "num_input": len(records),
        "num_written": 0,
        "num_missing_audio": 0,
        "num_skipped_emotion": 0,
        "num_no_events": 0,
        "num_flamingo_failed": 0,
        "num_qwen_failed": 0,
        "num_skipped_wrong_tone": 0,
        "num_wrong_tone_single_utterance_fallback": 0,
        "num_tone_enrichment_success": 0,
        "num_tone_enrichment_fallback": 0,
        "num_used_concatenated_directly": 0,
    }

    pending_qwen_records = []

    with (
        output_jsonl.open("w", encoding="utf-8") as f,
        skipped_jsonl.open("w", encoding="utf-8") as fskip,
        wrong_tone_jsonl.open("w", encoding="utf-8") as fwrong,
        debug_jsonl.open("w", encoding="utf-8") as fdebug,
    ):
        if use_concatenated_samples_directly:
            print("Using concatenated samples directly; Flamingo/Qwen tone enrichment is bypassed.")
        elif use_flamingo:
            print("Loading Flamingo...")
            flamingo_model, flamingo_processor = load_flamingo_next(
                model_id=flamingo_model_id,
            )

        for idx, record in enumerate(records):
            record = dict(record)
            record_id = record.get("id", f"record_{idx:06d}")

            if should_skip_record(record, skip_emotions=skip_emotions):
                stats["num_skipped_emotion"] += 1
                write_skipped_record(fskip, record, "skipped_emotion")
                continue

            if "audio_path" not in record:
                print(f"[SKIP] Missing audio_path in record: {record_id}")
                stats["num_missing_audio"] += 1
                write_skipped_record(fskip, record, "missing_audio_path")
                continue

            audio_path = resolve_audio_path(record["audio_path"], audio_root=audio_root)

            if not audio_path.is_file():
                print(f"[SKIP] Missing audio file: {audio_path}")
                stats["num_missing_audio"] += 1
                tmp_record = dict(record)
                tmp_record["audio_path"] = str(audio_path)
                write_skipped_record(fskip, tmp_record, "missing_audio_file")
                continue

            duration = get_audio_duration(audio_path)

            events = record.get("events", [])
            if not events:
                print(f"[SKIP] No events in record: {record_id}")
                stats["num_no_events"] += 1
                write_skipped_record(fskip, record, "no_events")
                continue

            formatting = build_blank_tone_formatting_from_events(events)
            target_text_before_tone_enrichment, target_text_before_source = select_existing_concatenated_target_text(
                record=record,
                events=events,
                target_keys=("target_text", "concatenated_target_text"),
                allow_build_from_events=True,
            )

            if use_concatenated_samples_directly:
                direct_target_text, direct_target_source = select_existing_concatenated_target_text(
                    record=record,
                    events=events,
                    target_keys=direct_concatenated_target_keys,
                    allow_build_from_events=allow_build_target_when_direct_missing,
                )

                if not direct_target_text.strip():
                    print(f"[SKIP] No direct concatenated target text for record: {record_id}")
                    stats["num_no_events"] += 1
                    write_skipped_record(
                        fskip,
                        record,
                        "missing_direct_concatenated_target_text",
                        {"direct_concatenated_target_keys": list(direct_concatenated_target_keys)},
                    )
                    continue

                for event in events:
                    event["source_audio"] = str(audio_path)
                    if duration is not None:
                        event["audio_duration"] = round(duration, 3)

                expected_segments = len(events)
                actual_segments = count_speech_entries(direct_target_text)

                record["audio_path"] = str(audio_path)
                record["events"] = events
                record["num_segments"] = len(events)
                record["target_text"] = direct_target_text
                record["concatenated_target_text"] = direct_target_text
                record["tone_final_output"] = direct_target_text
                record["target_text_before_tone_enrichment"] = target_text_before_tone_enrichment
                record["target_text_before_tone_enrichment_source"] = target_text_before_source
                record["direct_concatenated_target_source"] = direct_target_source
                record["used_concatenated_samples_directly"] = True
                record["event_tones_are_updated"] = False
                record["event_tones_are_not_updated"] = True
                record["tone_enrichment_status"] = "used_concatenated_samples_directly"
                if actual_segments != expected_segments:
                    record["tone_enrichment_status"] = "used_concatenated_samples_directly_segment_count_mismatch"
                record["tone_enrichment_expected_segments"] = expected_segments
                record["tone_enrichment_actual_segments"] = actual_segments
                record["instruction"] = (
                    "Describe the timestamped speech, vocal tone, "
                    "and affective events in the audio."
                )
                if duration is not None:
                    record["audio_duration"] = round(duration, 3)

                debug_record = {
                    **record,
                    "index": idx,
                    "qwen_event_tone_extraction": {
                        "events": [],
                        "ok": False,
                        "reason": "bypassed_use_concatenated_samples_directly",
                        "qwen_raw": "",
                    },
                    "flamingo_raw": record.get("flamingo_raw", ""),
                    "tone_flamingo_cleaned": record.get("tone_flamingo_cleaned", "not generated"),
                }

                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
                stats["num_written"] += 1
                stats["num_used_concatenated_directly"] += 1

                if stats["num_written"] % 25 == 0:
                    print(f"[OK] Written {stats['num_written']} records")

                continue

            acoustic_features = {}
            acoustic_summary = "acoustic features unavailable"
            if use_parselmouth_features:
                try:
                    acoustic_features, acoustic_summary = extract_parselmouth_features(audio_path)
                except Exception as ex:
                    print(f"[WARN] Parselmouth feature extraction failed for {record_id}: {ex}")
                    acoustic_features = {}
                    acoustic_summary = "acoustic features unavailable"

            need_tone = overwrite_existing_tone or any(not e.get("tone") for e in events)

            if use_flamingo and need_tone:
                try:
                    flamingo_cleaned, flamingo_raw = generate_flamingo_tone(
                        audio_path=audio_path,
                        model=flamingo_model,
                        processor=flamingo_processor,
                        max_new_tokens=flamingo_max_new_tokens,
                    )
                except Exception as ex:
                    print(f"[WARN] Flamingo failed for {record_id}: {ex}")
                    stats["num_flamingo_failed"] += 1
                    flamingo_cleaned = "unclear vocal tone"
                    flamingo_raw = ""
            else:
                flamingo_cleaned = record.get("tone_flamingo_cleaned", "not generated")
                flamingo_raw = record.get("flamingo_raw", "")

            for event in events:
                event["source_audio"] = str(audio_path)
                if duration is not None:
                    event["audio_duration"] = round(duration, 3)

            record["audio_path"] = str(audio_path)
            record["events"] = events
            record["num_segments"] = len(events)
            record["blank_tone_formatting"] = formatting
            record["target_text_before_tone_enrichment"] = target_text_before_tone_enrichment
            record["target_text_before_tone_enrichment_source"] = target_text_before_source
            record["used_concatenated_samples_directly"] = False
            record["tone_flamingo_cleaned"] = flamingo_cleaned
            record["flamingo_raw"] = flamingo_raw
            record["parselmouth_features"] = acoustic_features
            record["parselmouth_acoustic_summary"] = acoustic_summary
            record["instruction"] = (
                "Describe the timestamped speech, vocal tone, "
                "and affective events in the audio."
            )
            if duration is not None:
                record["audio_duration"] = round(duration, 3)

            debug_record = {
                **record,
                "index": idx,
                "qwen_event_tone_extraction": {
                    "events": [],
                    "ok": False,
                    "reason": "deferred_until_after_flamingo_offload" if use_tone_extractor_llm else "disabled",
                    "qwen_raw": "",
                },
            }

            if use_tone_extractor_llm and use_flamingo and need_tone:
                pending_qwen_records.append({
                    "record": record,
                    "debug_record": debug_record,
                    "events": events,
                    "flamingo_raw": flamingo_raw,
                    "flamingo_cleaned": flamingo_cleaned,
                })
            else:
                # Without Qwen, we do not trust the global Flamingo text as per-event tones.
                # Keep the existing target for safety.
                record["target_text"] = target_text_before_tone_enrichment
                record["concatenated_target_text"] = target_text_before_tone_enrichment
                record["tone_final_output"] = target_text_before_tone_enrichment
                record["event_tones_are_updated"] = False
                record["event_tones_are_not_updated"] = True
                record["tone_enrichment_status"] = "qwen_disabled_or_no_tone_needed"
                record["tone_enrichment_expected_segments"] = len(events)
                record["tone_enrichment_actual_segments"] = count_speech_entries(record["target_text"])

                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
                stats["num_written"] += 1
                stats["num_tone_enrichment_fallback"] += 1

                if stats["num_written"] % 25 == 0:
                    print(f"[OK] Written {stats['num_written']} records")

        if use_tone_extractor_llm and use_flamingo and not use_concatenated_samples_directly:
            print(f"Deferred Qwen extraction records: {len(pending_qwen_records)}")

            if flamingo_model is not None:
                print("Offloading Flamingo before loading Qwen...")
                del flamingo_model
                flamingo_model = None
            if flamingo_processor is not None:
                del flamingo_processor
                flamingo_processor = None
            cleanup_cuda()

            print("Loading tone extractor LLM after Flamingo offload...")
            model_llm, tokenizer_llm = load_tone_extractor_llm(
                model_id=tone_extractor_model_id,
            )

            for pending in pending_qwen_records:
                record = pending["record"]
                debug_record = pending["debug_record"]
                events = pending["events"]
                record_id = record.get("id", "unknown_record")
                flamingo_raw = pending["flamingo_raw"]

                if flamingo_raw.strip():
                    try:
                        qwen_extraction = extract_event_speech_tone_from_flamingo_raw_with_qwen(
                            flamingo_raw=flamingo_raw,
                            events=events,
                            model=model_llm,
                            tokenizer=tokenizer_llm,
                            max_new_tokens=qwen_max_new_tokens,
                        )
                    except Exception as ex:
                        print(f"[WARN] Qwen event tone extractor failed for {record_id}: {ex}")
                        stats["num_qwen_failed"] += 1
                        qwen_extraction = {
                            "events": [],
                            "ok": False,
                            "reason": "exception",
                            "exception": str(ex),
                            "qwen_raw": "",
                        }
                else:
                    stats["num_qwen_failed"] += 1
                    qwen_extraction = {
                        "events": [],
                        "ok": False,
                        "reason": "empty_flamingo_raw",
                        "qwen_raw": "",
                    }

                extracted_events = qwen_extraction.get("events", [])
                wrong_tone_events = [
                    e for e in extracted_events
                    if is_wrong_tone_output(e.get("tone", ""))
                ]

                debug_record["qwen_event_tone_extraction"] = qwen_extraction
                debug_record["wrong_tone_events"] = wrong_tone_events

                if skip_wrong_tone and wrong_tone_events and not wrong_tone_fallback_to_single_utterance:
                    stats["num_skipped_wrong_tone"] += 1
                    wrong_tone_debug = {
                        "reason": "qwen_extracted_wrong_tone",
                        "audio_path": record.get("audio_path"),
                        "events": events,
                        "wrong_tone_events": wrong_tone_events,
                        "qwen_extraction": qwen_extraction,
                        "flamingo_raw": flamingo_raw,
                        "tone_flamingo_cleaned": record.get("tone_flamingo_cleaned"),
                        "parselmouth_features": record.get("parselmouth_features", {}),
                        "parselmouth_acoustic_summary": record.get("parselmouth_acoustic_summary", ""),
                    }
                    write_skipped_record(fskip, record, "qwen_extracted_wrong_tone", wrong_tone_debug)
                    write_skipped_record(fwrong, record, "qwen_extracted_wrong_tone", wrong_tone_debug)
                    fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
                    continue

                if qwen_extraction.get("ok"):
                    updated_events = []
                    extracted_speech_per_event = []
                    extracted_tone_per_event = []
                    extracted_timestamps_per_event = []
                    wrong_tone_fallback_events = []

                    for i, event in enumerate(events):
                        event = dict(event)
                        extracted = extracted_events[i]
                        extracted_speech = extracted.get("speech", "")
                        extracted_start = extracted.get("start", None)
                        extracted_end = extracted.get("end", None)
                        extracted_tone = extracted.get("tone", "")

                        extracted_speech_per_event.append(extracted_speech)
                        extracted_tone_per_event.append(extracted_tone)
                        extracted_timestamps_per_event.append({
                            "index": i,
                            "start": extracted_start,
                            "end": extracted_end,
                        })

                        if extracted_tone and not is_wrong_tone_output(extracted_tone):
                            event["tone"] = extracted_tone
                            event["tone_source"] = "qwen_triple_audio"
                        elif is_wrong_tone_output(extracted_tone) and wrong_tone_fallback_to_single_utterance:
                            fallback_tone = get_single_utterance_fallback_tone(event)
                            event["tone"] = fallback_tone
                            event["tone_source"] = "single_utterance_fallback_after_qwen_wrong_tone"
                            event["qwen_wrong_tone_replaced_with_single_utterance_tone"] = True
                            wrong_tone_fallback_events.append({
                                "index": i,
                                "qwen_tone": extracted_tone,
                                "fallback_tone": fallback_tone,
                            })
                        elif not event.get("tone"):
                            event["tone"] = "unclear vocal tone"
                            event["tone_source"] = "unclear_fallback"
                        else:
                            event["tone"] = strip_tone_prefix(event.get("tone", ""))
                            event["tone_source"] = "existing_single_utterance_tone"

                        event["qwen_extracted_speech"] = extracted_speech
                        event["qwen_extracted_start"] = extracted_start
                        event["qwen_extracted_end"] = extracted_end
                        event["qwen_extracted_timestamps_are_audit_only"] = True
                        event["qwen_extracted_tone"] = extracted_tone
                        updated_events.append(event)

                    target_text = build_target_text_from_events(updated_events)
                    actual_segments = count_speech_entries(target_text)
                    expected_segments = len(updated_events)

                    record["events"] = updated_events
                    record["qwen_extracted_speech_per_event"] = extracted_speech_per_event
                    record["qwen_extracted_tone_per_event"] = extracted_tone_per_event
                    record["qwen_extracted_timestamps_per_event"] = extracted_timestamps_per_event
                    record["qwen_extracted_timestamps_are_audit_only"] = True
                    record["qwen_event_tone_extraction"] = qwen_extraction
                    record["target_text"] = target_text
                    record["concatenated_target_text"] = target_text
                    record["tone_final_output"] = target_text
                    record["event_tones_are_updated"] = True
                    record["event_tones_are_not_updated"] = False
                    if wrong_tone_fallback_events:
                        record["tone_enrichment_status"] = "success_with_single_utterance_wrong_tone_fallback"
                        record["wrong_tone_single_utterance_fallback_events"] = wrong_tone_fallback_events
                        stats["num_wrong_tone_single_utterance_fallback"] += len(wrong_tone_fallback_events)
                    else:
                        record["tone_enrichment_status"] = "success"
                    record["tone_enrichment_expected_segments"] = expected_segments
                    record["tone_enrichment_actual_segments"] = actual_segments
                    stats["num_tone_enrichment_success"] += 1

                    debug_record["events"] = updated_events
                    debug_record["target_text"] = target_text
                    debug_record["concatenated_target_text"] = target_text
                    debug_record["tone_final_output"] = target_text
                    debug_record["qwen_extracted_speech_per_event"] = extracted_speech_per_event
                    debug_record["qwen_extracted_tone_per_event"] = extracted_tone_per_event
                    debug_record["qwen_extracted_timestamps_per_event"] = extracted_timestamps_per_event
                    debug_record["qwen_extracted_timestamps_are_audit_only"] = True
                    debug_record["wrong_tone_single_utterance_fallback_events"] = wrong_tone_fallback_events
                    debug_record["tone_enrichment_status"] = record["tone_enrichment_status"]
                else:
                    # Safe fallback: preserve the original target instead of inserting a
                    # whole-record Flamingo description into each event.
                    target_text = record["target_text_before_tone_enrichment"]
                    actual_segments = count_speech_entries(target_text)
                    expected_segments = len(events)

                    record["qwen_event_tone_extraction"] = qwen_extraction
                    record["target_text"] = target_text
                    record["concatenated_target_text"] = target_text
                    record["tone_final_output"] = target_text
                    record["event_tones_are_updated"] = False
                    record["event_tones_are_not_updated"] = True
                    record["tone_enrichment_status"] = f"fallback_{qwen_extraction.get('reason', 'qwen_failed')}"
                    record["tone_enrichment_expected_segments"] = expected_segments
                    record["tone_enrichment_actual_segments"] = actual_segments
                    stats["num_tone_enrichment_fallback"] += 1

                    debug_record["target_text"] = target_text
                    debug_record["concatenated_target_text"] = target_text
                    debug_record["tone_final_output"] = target_text
                    debug_record["tone_enrichment_status"] = record["tone_enrichment_status"]

                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                fdebug.write(json.dumps(debug_record, ensure_ascii=False) + "\n")
                stats["num_written"] += 1

                if stats["num_written"] % 25 == 0:
                    print(f"[OK] Written {stats['num_written']} records")

            if model_llm is not None:
                del model_llm
                model_llm = None
            if tokenizer_llm is not None:
                del tokenizer_llm
                tokenizer_llm = None
            cleanup_cuda()

    print(f"Saved JSONL: {output_jsonl}")
    print(f"Saved skipped JSONL: {skipped_jsonl}")
    print(f"Saved wrong-tone skipped JSONL: {wrong_tone_jsonl}")
    print(f"Saved debug JSONL: {debug_jsonl}")
    print(f"Written: {stats['num_written']}")
    print(f"Missing audio: {stats['num_missing_audio']}")
    print(f"Skipped because of emotion: {stats['num_skipped_emotion']}")
    print(f"No events: {stats['num_no_events']}")
    print(f"Flamingo failures: {stats['num_flamingo_failed']}")
    print(f"Qwen failures: {stats['num_qwen_failed']}")
    print(f"Skipped wrong tone: {stats['num_skipped_wrong_tone']}")
    print(f"Wrong-tone single-utterance fallbacks: {stats['num_wrong_tone_single_utterance_fallback']}")
    print(f"Tone enrichment success: {stats['num_tone_enrichment_success']}")
    print(f"Tone enrichment fallback: {stats['num_tone_enrichment_fallback']}")
    print(f"Used concatenated samples directly: {stats['num_used_concatenated_directly']}")


if __name__ == "__main__":
    enrich_concatenated_iemocap_records(
        input_jsonl=Path(
            "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/IEMOCAP_triple/IEMOCAP_triple_train2.jsonl"
        ),

        output_jsonl=Path(
            "/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/IEMOCAP_triple/iemocap_triple_train_final.jsonl"
        ),

        # Use this only if audio_path inside JSONL is relative.
        audio_root=None,

        use_flamingo=True,
        flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

        use_tone_extractor_llm=True,
        tone_extractor_model_id="Qwen/Qwen3-14B",

        flamingo_max_new_tokens=8192,
        qwen_max_new_tokens=2048,

        use_parselmouth_features=True,
        skip_emotions={"xxx", "oth", "unknown"},

        max_samples=None,

        overwrite_existing_tone=True,
        skip_wrong_tone=False,
        wrong_tone_fallback_to_single_utterance=True,

        # Set this to True if you want to bypass Flamingo/Qwen and use the
        # already-created target_text / concatenated_target_text directly.
        use_concatenated_samples_directly=True,
        direct_concatenated_target_keys=("target_text", "concatenated_target_text"),
        allow_build_target_when_direct_missing=True,
    )
