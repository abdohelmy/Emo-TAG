# from pathlib import Path
# import json
# import re

# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM


# # ============================================================
# # DFEW/MAFW tone annotation pipeline
# #
# # This script consumes the audio-processed JSONL records.
# # It DOES run Flamingo on rec["audio_path"] to produce Flamingo raw text,
# # then offloads Flamingo, loads Qwen, extracts speech/tone from Flamingo raw,
# # applies the Whisper-vs-Qwen-extracted-speech agreement check,
# # and writes the final training JSONL.
# #
# # It does NOT run VAD, Whisper, Parselmouth, soundfile, or video extraction.
# # ============================================================


# # ============================================================
# # Text normalization / agreement helpers
# # ============================================================

# def normalize_text(text: str) -> str:
#     """
#     Unicode-aware normalization.

#     Keeps letters and numbers from any language.
#     """
#     text = str(text or "").lower()
#     text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
#     text = re.sub(r"_+", " ", text)
#     text = re.sub(r"\s+", " ", text).strip()
#     return text


# def tokenize_text(text: str):
#     text = normalize_text(text)
#     return [] if not text else text.split()


# def json_dumps(x):
#     return json.dumps(x, ensure_ascii=False)


# def strip_tone_prefix(tone: str) -> str:
#     tone = re.sub(r"^\[tone\]\s*:?", "", str(tone), flags=re.IGNORECASE).strip()
#     tone = re.sub(r"^tone\s*:?", "", tone, flags=re.IGNORECASE).strip()
#     return tone


# def looks_like_bad_transcript(text: str):
#     """
#     Lightweight transcript sanity check.

#     Unicode-safe: does not reject valid non-English transcripts simply because
#     they contain non-Latin characters. It only catches empty strings, common
#     boilerplate/noise phrases, and single English filler tokens.
#     """
#     raw = str(text or "").strip()
#     if not raw:
#         return True

#     text_norm = normalize_text(raw)
#     tokens = tokenize_text(raw)

#     if len(tokens) == 0:
#         return True

#     bad_phrases = {
#         "thank you for watching",
#         "thanks for watching",
#         "thanks for watching this video",
#         "subscribe",
#         "like and subscribe",
#         "music",
#         "applause",
#         "subtitle",
#         "caption",
#         "inaudible",
#         "no speech",
#         "unclear speech",
#         "not generated",
#     }

#     if any(p in text_norm for p in bad_phrases):
#         return True

#     # Only reject one-token filler words when that token is Latin/English-like.
#     # This avoids treating valid one-token non-English utterances as bad.
#     if len(tokens) == 1 and re.fullmatch(r"[a-z']+", tokens[0]):
#         if tokens[0] in {"uh", "um", "ah", "oh", "hmm", "hm"}:
#             return True

#     return False


# def choose_primary_speech_reference(
#     whisper_asr_text: str,
#     flamingo_speech: str = "",
# ):
#     """
#     Always use Whisper as the speech source.

#     Policy:
#     - Whisper is the only transcript authority.
#     - Flamingo/Qwen speech is never used as transcript fallback.
#     - If Whisper is empty/invalid, the sample is skipped.
#     """
#     whisper = str(whisper_asr_text or "").strip()
#     whisper_bad = looks_like_bad_transcript(whisper)

#     return {
#         "primary_speech": whisper,
#         "primary_speech_source": "whisper",
#         "speech_reference_policy": "whisper_only",
#         "whisper_bad": whisper_bad,
#         "flamingo_bad": None,
#     }


# def is_english_language_code(lang):
#     if lang is None:
#         return False
#     lang = str(lang).strip().lower()
#     return lang in {"en", "eng", "english"}


# def should_run_wer_for_language(whisper_language, skip_wer_for_non_english: bool = True):
#     """
#     Decide whether Whisper-vs-Qwen WER should run.
#     """
#     if not skip_wer_for_non_english:
#         return True
#     return is_english_language_code(whisper_language)


# # ============================================================
# # Flamingo Next Think, copied from the MELD tone annotation logic
# # ============================================================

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
#     text = str(text or "").strip()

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

#     text = re.sub(
#         r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
#         "",
#         text,
#     )
#     text = re.sub(r"<\|[\d.]+\|>s?", "", text)

#     text = text.strip(" .,\n\t")

#     if not text:
#         text = "unclear vocal tone"

#     return text


# @torch.inference_mode()
# def generate_flamingo_tone(
#     audio_path: Path,
#     model,
#     processor,
#     max_new_tokens: int = 4096,
# ):
#     prompt = (
#         "Reason step by step with timestamps before answering. "
#         "Listen to the speech and extract the spoken words and vocal tone. "
#         "Do not infer the emotion label. "
#         "For the tone be descreptive, mention emotional cues such as pitch, loudness, speaking rate, pauses, tension, laughter, pace, delivery,"
#         "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
#         "Focus on how the words are spoken, not just what is spoken. "
#         "Be descriptive but do not add details not supported by the audio. "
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


# # ============================================================
# # Qwen tone extractor
# # ============================================================

# def load_text_llm(
#     model_id: str = "Qwen/Qwen3-14B",
#     dtype=torch.bfloat16,
# ):
#     tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

#     model_llm = AutoModelForCausalLM.from_pretrained(
#         model_id,
#         torch_dtype=dtype,
#         device_map="cuda" if torch.cuda.is_available() else "auto",
#         trust_remote_code=True,
#     ).eval()

#     return model_llm, tokenizer


# def _strip_code_fences(text: str) -> str:
#     text = str(text or "").strip()
#     text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
#     text = re.sub(r"\s*```$", "", text)
#     return text.strip()


# def _extract_first_json_object(text: str):
#     """
#     Extract the first valid JSON object from a model output.

#     Robust to code fences, Qwen thinking text, extra text before/after JSON,
#     and multiple JSON-like spans.
#     """
#     text = _strip_code_fences(text)
#     decoder = json.JSONDecoder()

#     for i, ch in enumerate(text):
#         if ch != "{":
#             continue
#         try:
#             obj, _ = decoder.raw_decode(text[i:])
#             if isinstance(obj, dict):
#                 return obj
#         except json.JSONDecodeError:
#             continue

#     return None


# def _normalize_extracted_field(x: str) -> str:
#     x = str(x or "").strip()
#     x = re.sub(r"^\s*\[(speech|tone)\]\s*:?", "", x, flags=re.IGNORECASE).strip()
#     x = re.sub(r"^\s*(speech|tone)\s*:?", "", x, flags=re.IGNORECASE).strip()
#     x = x.strip(" \n\t\"'`")
#     x = re.sub(r"\s+", " ", x)
#     return x.strip()


# def is_wrong_tone_output(tone: str) -> bool:
#     """
#     True only when Qwen explicitly outputs wrong tone.
#     """
#     x = strip_tone_prefix(str(tone or "")).strip().lower()
#     x = re.sub(r"[\s\.!,;:]+$", "", x).strip()
#     return x == "wrong tone"


# def is_unclear_speech(text: str) -> bool:
#     """
#     Used only by the optional Whisper-vs-Qwen speech agreement check.
#     """
#     text_norm = normalize_text(text)
#     if not text_norm:
#         return True

#     unclear_phrases = {
#         "unclear speech",
#         "no clear speech",
#         "speech unclear",
#         "inaudible",
#         "not generated",
#         "unknown",
#         "n a",
#         "none",
#         "not available",
#     }
#     return text_norm in unclear_phrases or any(p in text_norm for p in unclear_phrases)


# @torch.inference_mode()
# def extract_speech_tone_from_flamingo_raw_with_qwen(
#     flamingo_raw: str,
#     model_llm,
#     tokenizer,
#     max_new_tokens: int = 2048,
#     emotion: str = "",
#     enable_thinking: bool = True,
#     do_sample: bool = True,
#     temperature: float = 0.6,
#     top_p: float = 0.95,
#     top_k: int = 20,
# ):
#     """
#     Emotion-aware reusable Qwen extractor adapted from the MELD tone annotation
#     script.

#     Important policy:
#     - Empty Flamingo raw text or invalid/non-JSON Qwen output is extraction failure.
#     - Empty tone is returned as "", and the caller skips it.
#     - "wrong tone" is returned as-is, and the caller skips it.
#     """
#     flamingo_raw = str(flamingo_raw or "").strip()
#     emotion = str(emotion or "").strip()

#     if not flamingo_raw:
#         return {
#             "speech": "",
#             "tone": "",
#             "ok": False,
#             "reason": "empty_flamingo_raw",
#             "qwen_raw": "",
#         }

#     system_prompt = (
#         "You are an affective and emotionally aware extraction model. "
#         "Do not invent missing tone or speech."
#     )

#     user_prompt = f"""
# Extract the spoken speech and vocal tone from below.

# Return ONLY valid JSON with exactly these keys:
# {{
#   "speech": "...",
#   "tone": "..."
# }}

# Rules:
# - Use the full text, including any <think> trace and final answer.
# - The speech is the transcript/spoken words if present.
# - The speech is usually scattered in segments between quotation marks; concatenate quoted speech spans without repetition.
# - Extract the tone from the full text.
# - The tone should summarize the vocal/acoustic delivery, not the semantic content.
# - Be descriptive but concise.
# - The tone description should be one or two concise sentences, usually around 15-35 words.
# - Focus on emotional and acoustic cues, including pitch, loudness, pace, pauses, tension, laughter, sighing, crying, shouting, whispering, breathiness, hesitation, trembling, or vocal strain, if present.
# - Do not include unnecessary explanation or preamble.
# - Do not add details that are not supported by the text.
# - The extracted tone should be consistent with the given emotion, but not necessarily identical.
# - If the tone is clearly inconsistent with the given emotion, output "wrong tone" as the tone.
# - If speech is not present, set "speech" to "".
# - If tone is not present, set "tone" to "".

# Emotion:
# {emotion}

# Text:
# {flamingo_raw}
# """.strip()

#     messages = [
#         {"role": "system", "content": system_prompt},
#         {"role": "user", "content": user_prompt},
#     ]

#     try:
#         text = tokenizer.apply_chat_template(
#             messages,
#             tokenize=False,
#             add_generation_prompt=True,
#             enable_thinking=enable_thinking,
#         )
#     except TypeError:
#         text = tokenizer.apply_chat_template(
#             messages,
#             tokenize=False,
#             add_generation_prompt=True,
#         )

#     model_inputs = tokenizer(
#         [text],
#         return_tensors="pt",
#     )

#     model_inputs = {
#         k: v.to(model_llm.device)
#         for k, v in model_inputs.items()
#     }

#     generation_kwargs = {
#         "max_new_tokens": max_new_tokens,
#         "do_sample": do_sample,
#     }

#     if do_sample:
#         generation_kwargs.update({
#             "temperature": temperature,
#             "top_p": top_p,
#             "top_k": top_k,
#         })

#     generated_ids = model_llm.generate(
#         **model_inputs,
#         **generation_kwargs,
#     )

#     completion_ids = [
#         output_ids[len(input_ids):]
#         for input_ids, output_ids in zip(model_inputs["input_ids"], generated_ids)
#     ]

#     qwen_raw = tokenizer.batch_decode(
#         completion_ids,
#         skip_special_tokens=True,
#         clean_up_tokenization_spaces=False,
#     )[0].strip()

#     obj = _extract_first_json_object(qwen_raw)

#     if not isinstance(obj, dict):
#         return {
#             "speech": "",
#             "tone": "",
#             "ok": False,
#             "reason": "qwen_output_not_valid_json",
#             "qwen_raw": qwen_raw,
#         }

#     speech = _normalize_extracted_field(obj.get("speech", ""))
#     tone = _normalize_extracted_field(obj.get("tone", ""))

#     return {
#         "speech": speech,
#         "tone": tone,
#         "ok": True,
#         "reason": "ok",
#         "qwen_raw": qwen_raw,
#     }


# # ============================================================
# # Whisper-vs-Qwen speech agreement
# # ============================================================

# def levenshtein_distance(ref_tokens, hyp_tokens):
#     """Token-level Levenshtein distance."""
#     n = len(ref_tokens)
#     m = len(hyp_tokens)

#     if n == 0:
#         return m
#     if m == 0:
#         return n

#     prev = list(range(m + 1))
#     for i in range(1, n + 1):
#         cur = [i] + [0] * m
#         for j in range(1, m + 1):
#             cost = 0 if ref_tokens[i - 1] == hyp_tokens[j - 1] else 1
#             cur[j] = min(
#                 prev[j] + 1,        # deletion
#                 cur[j - 1] + 1,     # insertion
#                 prev[j - 1] + cost, # substitution
#             )
#         prev = cur

#     return prev[m]


# def word_error_rate(ref_text: str, hyp_text: str):
#     ref_tokens = tokenize_text(ref_text)
#     hyp_tokens = tokenize_text(hyp_text)

#     if len(ref_tokens) == 0:
#         return 1.0 if len(hyp_tokens) > 0 else 0.0

#     dist = levenshtein_distance(ref_tokens, hyp_tokens)
#     return dist / max(1, len(ref_tokens))


# def sequence_similarity(a_text: str, b_text: str):
#     import difflib

#     a_norm = normalize_text(a_text)
#     b_norm = normalize_text(b_text)

#     if not a_norm or not b_norm:
#         return 0.0

#     return difflib.SequenceMatcher(None, a_norm, b_norm).ratio()


# def check_whisper_qwen_speech_wer_agreement(
#     whisper_text: str,
#     qwen_speech: str,
#     max_wer: float = 0.40,
#     min_sequence_similarity: float = 0.50,
#     min_words_for_wer: int = 4,
#     skip_missing_qwen_speech: bool = True,
# ):
#     """
#     Compares Whisper reference speech against Qwen-extracted speech from
#     Flamingo raw output.

#     Policy:
#     - If Whisper is empty/bad, skip.
#     - If Qwen speech is missing, skip by default.
#     - For normal-length references, keep when WER <= max_wer or similarity passes.
#     - For very short references, WER is unstable, so use sequence similarity.
#     """
#     whisper = str(whisper_text or "").strip()
#     qwen = str(qwen_speech or "").strip()

#     ref_tokens = tokenize_text(whisper)
#     hyp_tokens = tokenize_text(qwen)

#     wer = word_error_rate(whisper, qwen)
#     sim = sequence_similarity(whisper, qwen)

#     result = {
#         "agreement_type": "whisper_vs_qwen_extracted_speech_wer",
#         "whisper_text": whisper,
#         "qwen_extracted_speech": qwen,
#         "wer": round(float(wer), 4),
#         "sequence_similarity": round(float(sim), 4),
#         "num_ref_words": len(ref_tokens),
#         "num_hyp_words": len(hyp_tokens),
#         "max_wer": max_wer,
#         "min_sequence_similarity": min_sequence_similarity,
#         "min_words_for_wer": min_words_for_wer,
#         "skip_missing_qwen_speech": skip_missing_qwen_speech,
#     }

#     if looks_like_bad_transcript(whisper):
#         result["status"] = "bad_whisper_reference"
#         result["reason"] = "whisper_reference_is_empty_or_invalid"
#         result["keep"] = False
#         return False, result

#     if is_unclear_speech(qwen):
#         result["status"] = "missing_qwen_extracted_speech"
#         result["reason"] = "qwen_did_not_extract_speech_from_flamingo_raw"
#         result["keep"] = not skip_missing_qwen_speech
#         return result["keep"], result

#     if len(ref_tokens) < min_words_for_wer:
#         ok = sim >= min_sequence_similarity
#         result["status"] = "agree_short_reference" if ok else "disagree_short_reference"
#         result["reason"] = (
#             "short_reference_sequence_similarity_passed"
#             if ok else
#             "short_reference_sequence_similarity_too_low"
#         )
#         result["keep"] = ok
#         return ok, result

#     ok = (wer <= max_wer) or (sim >= min_sequence_similarity)
#     result["status"] = "agree" if ok else "substantial_disagreement"
#     result["reason"] = (
#         "wer_or_sequence_similarity_passed"
#         if ok else
#         "wer_too_high_and_sequence_similarity_too_low"
#     )
#     result["keep"] = ok
#     return ok, result


# # ============================================================
# # Target formatting / utilities
# # ============================================================

# def build_target_text(event):
#     tone = strip_tone_prefix(str(event.get("tone", "")).strip())
#     if not tone:
#         # Should not happen because empty Qwen tone is skipped before writing.
#         tone = "unclear vocal tone"

#     speech_text = str(event.get("utterance", "")).strip()
#     if not speech_text:
#         speech_text = str(event.get("speech", "")).strip()
#     if not speech_text:
#         speech_text = "unclear speech"

#     start = float(event.get("start", 0.0) or 0.0)
#     end = float(event.get("end", 0.0) or 0.0)

#     text = f'[speech] <{event["speaker"]}>: "{speech_text}"'
#     text += (
#         f' from <|{start:.2f}|>s to <|{end:.2f}|>s, '
#         f'[tone] {tone}'
#     )

#     if event.get("emotion") is not None:
#         text += f', [emotion] {event["emotion"]}'

#     text += "."
#     return text


# def cleanup_torch_models(*objs):
#     """
#     Delete large model objects and clear CUDA cache before loading the next model.
#     """
#     import gc

#     for obj in objs:
#         try:
#             del obj
#         except Exception:
#             pass

#     gc.collect()

#     if torch.cuda.is_available():
#         torch.cuda.empty_cache()
#         torch.cuda.ipc_collect()


# def resolve_audio_path(path_value, audio_base_dir: Path | None = None) -> Path:
#     """
#     Resolve relative audio paths.

#     If audio_base_dir is provided and path_value is relative, use
#     audio_base_dir / path_value. Otherwise use path_value as-is.
#     """
#     p = Path(str(path_value or ""))

#     if not str(p):
#         return p

#     if p.is_absolute():
#         return p

#     if p.exists():
#         return p

#     if audio_base_dir is not None:
#         return Path(audio_base_dir) / p

#     return p


# def read_jsonl(path: Path):
#     records = []
#     with Path(path).open("r", encoding="utf-8") as f:
#         for line in f:
#             line = line.strip()
#             if not line:
#                 continue
#             records.append(json.loads(line))
#     return records


# def write_skip(f_skip, record: dict):
#     f_skip.write(json_dumps(record) + "\n")


# # ============================================================
# # Main DFEW/MAFW Flamingo + Qwen tone pipeline
# # ============================================================

# def build_dfew_mafw_qwen_final_pass(
#     intermediate_jsonl: Path,
#     output_root: Path,
#     dataset_name: str,
#     split: str = "train",

#     audio_base_dir: Path | None = None,

#     use_flamingo: bool = True,
#     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",
#     flamingo_max_new_tokens: int = 2048,
#     run_flamingo_on_original_audio: bool = True,

#     use_text_llm_extractor: bool = True,
#     text_llm_model_id: str = "Qwen/Qwen3-14B",
#     qwen_max_new_tokens: int = 2048,
#     qwen_enable_thinking: bool = True,
#     qwen_do_sample: bool = True,
#     qwen_temperature: float = 0.6,
#     qwen_top_p: float = 0.95,
#     qwen_top_k: int = 20,

#     # Final deterministic agreement check:
#     # Whisper reference vs Qwen-extracted speech from Flamingo raw.
#     use_qwen_speech_wer_agreement: bool = True,
#     max_qwen_speech_wer: float = 0.40,
#     min_qwen_speech_sequence_similarity: float = 0.50,
#     min_words_for_wer: int = 4,
#     skip_missing_qwen_speech_for_agreement: bool = True,
#     skip_wer_for_non_english: bool = True,

#     # Final JSONL size:
#     # False keeps saved training records compact.
#     # True keeps a nested debug block for auditing.
#     keep_debug_fields: bool = False,
# ):
#     """
#     Full tone annotation pass for DFEW/MAFW audio-processed records.

#     Steps:
#     1. Read the audio-processed JSONL.
#     2. Validate the Whisper transcript.
#     3. Load Flamingo and run it on rec["audio_path"] to produce:
#        - tone_flamingo
#        - flamingo_raw
#     4. Optionally run Flamingo on rec["original_audio_path"] for audit only.
#     5. Offload Flamingo.
#     6. Load Qwen.
#     7. Extract qwen_extracted_speech/qwen_extracted_tone from flamingo_raw.
#     8. Skip when Qwen tone is exactly "wrong tone".
#     9. Skip when Qwen tone is empty.
#     10. Optionally reject by Whisper-vs-Qwen-extracted-speech WER/similarity.
#     11. Write final JSONL with Qwen tone only.

#     There is intentionally no Flamingo-tone fallback for final target_text.
#     """
#     if not use_text_llm_extractor:
#         raise ValueError(
#             "use_text_llm_extractor=False is not supported in this no-fallback pipeline. "
#             "Final tone must come from Qwen; otherwise samples cannot be written safely."
#         )

#     intermediate_jsonl = Path(intermediate_jsonl)
#     output_root = Path(output_root)
#     output_root.mkdir(parents=True, exist_ok=True)

#     output_jsonl = output_root / f"{dataset_name.lower()}_{split}_audio_timeline_qwen_wer.jsonl"
#     skipped_jsonl = output_root / f"{dataset_name.lower()}_{split}_qwen_wer_skipped.jsonl"
#     wrong_tone_jsonl = output_root / f"{dataset_name.lower()}_{split}_wrong_or_empty_tone_skipped.jsonl"
#     debug_jsonl = output_root / f"{dataset_name.lower()}_{split}_flamingo_qwen_debug.jsonl"

#     records = read_jsonl(intermediate_jsonl)
#     print(f"Loaded audio-processed records: {len(records)}")

#     stats = {
#         "num_input": len(records),
#         "num_flamingo_failed": 0,
#         "num_missing_audio": 0,
#         "num_bad_whisper": 0,
#         "num_qwen_failed": 0,
#         "num_skipped_wrong_tone": 0,
#         "num_skipped_empty_tone": 0,
#         "num_speech_agreement_failed": 0,
#         "num_written": 0,
#     }

#     flamingo_model, flamingo_processor = None, None
#     model_llm, tokenizer_llm = None, None

#     with (
#         output_jsonl.open("w", encoding="utf-8") as f_out,
#         skipped_jsonl.open("w", encoding="utf-8") as f_skip,
#         wrong_tone_jsonl.open("w", encoding="utf-8") as f_wrong,
#         debug_jsonl.open("w", encoding="utf-8") as f_debug,
#     ):
#         pending_qwen_records = []

#         # ------------------------------------------------------------
#         # Pass A: Flamingo generation on final selected audio_path
#         # ------------------------------------------------------------
#         if use_flamingo:
#             print("Loading Flamingo...")
#             flamingo_model, flamingo_processor = load_flamingo_next(
#                 model_id=flamingo_model_id,
#             )

#         for line_idx, rec in enumerate(records):
#             sample_id = rec.get("id", line_idx)

#             whisper_asr_text = rec.get("whisper_asr_text", "")
#             whisper_main_segment_text = rec.get("whisper_main_segment_text", "")
#             whisper_text_for_speech_reference = (
#                 whisper_main_segment_text
#                 if str(whisper_main_segment_text).strip()
#                 else whisper_asr_text
#             )
#             whisper_language = rec.get("whisper_raw_language")

#             if looks_like_bad_transcript(whisper_text_for_speech_reference):
#                 stats["num_bad_whisper"] += 1
#                 skip_record = {
#                     "id": sample_id,
#                     "index": rec.get("index"),
#                     "source_video": rec.get("source_video"),
#                     "audio_path": rec.get("original_audio_path"),
#                     "selected_audio_path": rec.get("audio_path"),
#                     "reason": "empty_or_invalid_whisper_asr_before_flamingo",
#                     "whisper_asr_text": whisper_asr_text,
#                     "whisper_main_segment_text": whisper_main_segment_text,
#                     "whisper_language": whisper_language,
#                     "metadata": rec.get("metadata", {}),
#                 }
#                 write_skip(f_skip, skip_record)
#                 print(f"[SKIP] Empty/invalid Whisper ASR before Flamingo {sample_id}")
#                 continue

#             selected_audio_path = resolve_audio_path(rec.get("audio_path", ""), audio_base_dir)
#             if not selected_audio_path.exists():
#                 stats["num_missing_audio"] += 1
#                 skip_record = {
#                     "id": sample_id,
#                     "index": rec.get("index"),
#                     "source_video": rec.get("source_video"),
#                     "audio_path": rec.get("original_audio_path"),
#                     "selected_audio_path": rec.get("audio_path"),
#                     "resolved_selected_audio_path": str(selected_audio_path),
#                     "reason": "selected_audio_path_missing_before_flamingo",
#                     "metadata": rec.get("metadata", {}),
#                 }
#                 write_skip(f_skip, skip_record)
#                 print(f"[SKIP] Missing selected audio for Flamingo {sample_id}: {selected_audio_path}")
#                 continue

#             acoustic_summary = rec.get("parselmouth_acoustic_summary", "acoustic features unavailable")
#             acoustic_features = rec.get("parselmouth_features", {})
#             speech_stats = rec.get("speech_stats", {})
#             emotion = rec.get("emotion")
#             annotation_utterance = str(rec.get("utterance", "") or "").strip()

#             speech_choice = choose_primary_speech_reference(
#                 whisper_asr_text=whisper_text_for_speech_reference,
#                 flamingo_speech="",
#             )
#             speech_choice["full_whisper_asr_text"] = whisper_asr_text
#             speech_choice["whisper_main_segment_text"] = whisper_main_segment_text
#             speech_choice["whisper_reference_used"] = whisper_text_for_speech_reference

#             primary_speech_reference = speech_choice["primary_speech"]

#             if use_flamingo:
#                 try:
#                     tone_flamingo, flamingo_raw = generate_flamingo_tone(
#                         audio_path=selected_audio_path,
#                         model=flamingo_model,
#                         processor=flamingo_processor,
#                         max_new_tokens=flamingo_max_new_tokens,
#                     )
#                 except Exception as ex:
#                     stats["num_flamingo_failed"] += 1
#                     tone_flamingo = ""
#                     flamingo_raw = ""
#                     skip_record = {
#                         "id": sample_id,
#                         "index": rec.get("index"),
#                         "source_video": rec.get("source_video"),
#                         "audio_path": rec.get("original_audio_path"),
#                         "selected_audio_path": rec.get("audio_path"),
#                         "resolved_selected_audio_path": str(selected_audio_path),
#                         "reason": "flamingo_final_audio_failed",
#                         "error": str(ex),
#                         "whisper_asr_text": whisper_asr_text,
#                         "whisper_main_segment_text": whisper_main_segment_text,
#                         "metadata": rec.get("metadata", {}),
#                     }
#                     write_skip(f_skip, skip_record)
#                     print(f"[SKIP] Flamingo final-audio failed for {sample_id}: {ex}")
#                     continue

#                 tone_original_flamingo = ""
#                 flamingo_raw_original = ""
#                 original_audio_path = resolve_audio_path(rec.get("original_audio_path", ""), audio_base_dir)
#                 if run_flamingo_on_original_audio and str(original_audio_path) and original_audio_path.exists():
#                     try:
#                         tone_original_flamingo, flamingo_raw_original = generate_flamingo_tone(
#                             audio_path=original_audio_path,
#                             model=flamingo_model,
#                             processor=flamingo_processor,
#                             max_new_tokens=flamingo_max_new_tokens,
#                         )
#                     except Exception as ex:
#                         print(f"[WARN] Flamingo original-audio failed for {sample_id}: {ex}")
#                         tone_original_flamingo = ""
#                         flamingo_raw_original = ""
#             else:
#                 # Compatibility/debug path only: use pre-existing Flamingo fields.
#                 # The normal path should keep use_flamingo=True.
#                 tone_flamingo = str(rec.get("tone_flamingo", "") or "").strip()
#                 flamingo_raw = str(rec.get("flamingo_raw", "") or "").strip()
#                 tone_original_flamingo = str(rec.get("tone_original_flamingo", "") or "").strip()
#                 flamingo_raw_original = str(rec.get("flamingo_raw_original", "") or "").strip()

#             if not str(flamingo_raw or "").strip():
#                 stats["num_flamingo_failed"] += 1
#                 skip_record = {
#                     "id": sample_id,
#                     "index": rec.get("index"),
#                     "source_video": rec.get("source_video"),
#                     "audio_path": rec.get("original_audio_path"),
#                     "selected_audio_path": rec.get("audio_path"),
#                     "resolved_selected_audio_path": str(selected_audio_path),
#                     "reason": "empty_flamingo_raw_after_generation",
#                     "tone_flamingo": tone_flamingo,
#                     "whisper_asr_text": whisper_asr_text,
#                     "whisper_main_segment_text": whisper_main_segment_text,
#                     "metadata": rec.get("metadata", {}),
#                 }
#                 write_skip(f_skip, skip_record)
#                 print(f"[SKIP] Empty Flamingo raw after generation for {sample_id}")
#                 continue

#             pending_qwen_records.append({
#                 "line_idx": line_idx,
#                 "rec": rec,
#                 "sample_id": sample_id,
#                 "selected_audio_path": selected_audio_path,
#                 "whisper_asr_text": whisper_asr_text,
#                 "whisper_main_segment_text": whisper_main_segment_text,
#                 "whisper_language": whisper_language,
#                 "primary_speech_reference": primary_speech_reference,
#                 "speech_choice": speech_choice,
#                 "emotion": emotion,
#                 "annotation_utterance": annotation_utterance,
#                 "tone_flamingo": tone_flamingo,
#                 "flamingo_raw": flamingo_raw,
#                 "tone_original_flamingo": tone_original_flamingo,
#                 "flamingo_raw_original": flamingo_raw_original,
#                 "acoustic_summary": acoustic_summary,
#                 "acoustic_features": acoustic_features,
#                 "speech_stats": speech_stats,
#             })

#             f_debug.write(json_dumps({
#                 "stage": "flamingo_done",
#                 "id": sample_id,
#                 "index": rec.get("index"),
#                 "selected_audio_path": str(selected_audio_path),
#                 "tone_flamingo": tone_flamingo,
#                 "flamingo_raw": flamingo_raw,
#                 "tone_original_flamingo": tone_original_flamingo,
#                 "flamingo_raw_original": flamingo_raw_original,
#             }) + "\n")

#             if len(pending_qwen_records) % 25 == 0:
#                 print(f"[FLAMINGO] Prepared {len(pending_qwen_records)} records for Qwen | id={sample_id}")

#         # ------------------------------------------------------------
#         # Offload Flamingo before loading Qwen, matching MELD design
#         # ------------------------------------------------------------
#         print(f"Deferred Qwen extraction records: {len(pending_qwen_records)}")

#         if flamingo_model is not None:
#             print("Offloading Flamingo before loading Qwen...")
#             del flamingo_model
#             flamingo_model = None
#         if flamingo_processor is not None:
#             del flamingo_processor
#             flamingo_processor = None

#         if torch.cuda.is_available():
#             torch.cuda.empty_cache()
#             torch.cuda.ipc_collect()

#         # ------------------------------------------------------------
#         # Pass B: Qwen extraction + agreement + final output
#         # ------------------------------------------------------------
#         print("Loading Qwen/text LLM after Flamingo offload...")
#         model_llm, tokenizer_llm = load_text_llm(
#             model_id=text_llm_model_id,
#         )

#         for pending in pending_qwen_records:
#             rec = pending["rec"]
#             sample_id = pending["sample_id"]
#             whisper_asr_text = pending["whisper_asr_text"]
#             whisper_main_segment_text = pending["whisper_main_segment_text"]
#             whisper_language = pending["whisper_language"]
#             primary_speech_reference = pending["primary_speech_reference"]
#             emotion = pending["emotion"]
#             annotation_utterance = pending["annotation_utterance"]
#             tone_flamingo = pending["tone_flamingo"]
#             flamingo_raw = pending["flamingo_raw"]
#             acoustic_summary = pending["acoustic_summary"]
#             acoustic_features = pending["acoustic_features"]
#             speech_stats = pending["speech_stats"]

#             try:
#                 qwen_extraction = extract_speech_tone_from_flamingo_raw_with_qwen(
#                     flamingo_raw=flamingo_raw,
#                     emotion=emotion,
#                     model_llm=model_llm,
#                     tokenizer=tokenizer_llm,
#                     max_new_tokens=qwen_max_new_tokens,
#                     enable_thinking=qwen_enable_thinking,
#                     do_sample=qwen_do_sample,
#                     temperature=qwen_temperature,
#                     top_p=qwen_top_p,
#                     top_k=qwen_top_k,
#                 )
#             except Exception as ex:
#                 print(f"[WARN] Qwen extraction failed for {sample_id}: {ex}")
#                 qwen_extraction = {
#                     "speech": "",
#                     "tone": "",
#                     "ok": False,
#                     "reason": "qwen_extraction_failed",
#                     "error": str(ex),
#                     "qwen_raw": "",
#                 }

#             if not qwen_extraction.get("ok", False):
#                 stats["num_qwen_failed"] += 1
#                 skip_record = {
#                     "id": sample_id,
#                     "index": rec.get("index"),
#                     "source_video": rec.get("source_video"),
#                     "audio_path": rec.get("original_audio_path"),
#                     "selected_audio_path": rec.get("audio_path"),
#                     "reason": qwen_extraction.get("reason", "qwen_extraction_failed"),
#                     "qwen_extraction": qwen_extraction,
#                     "whisper_asr_text": whisper_asr_text,
#                     "whisper_main_segment_text": whisper_main_segment_text,
#                     "tone_flamingo": tone_flamingo,
#                     "flamingo_raw": flamingo_raw,
#                     "metadata": rec.get("metadata", {}),
#                 }
#                 write_skip(f_skip, skip_record)
#                 print(f"[SKIP] Qwen extraction failed for {sample_id}: {qwen_extraction.get('reason')}")
#                 continue

#             qwen_extracted_speech = qwen_extraction.get("speech", "").strip()
#             qwen_extracted_tone = qwen_extraction.get("tone", "").strip()
#             qwen_raw_extraction = qwen_extraction.get("qwen_raw", "")

#             if is_wrong_tone_output(qwen_extracted_tone):
#                 stats["num_skipped_wrong_tone"] += 1
#                 wrong_tone_record = {
#                     "id": sample_id,
#                     "index": rec.get("index"),
#                     "source_video": rec.get("source_video"),
#                     "audio_path": rec.get("original_audio_path"),
#                     "selected_audio_path": rec.get("audio_path"),
#                     "reason": "qwen_extracted_wrong_tone",
#                     "target_emotion": emotion,
#                     "utterance": annotation_utterance,
#                     "whisper_asr_text": whisper_asr_text,
#                     "whisper_main_segment_text": whisper_main_segment_text,
#                     "whisper_reference_used": primary_speech_reference,
#                     "qwen_extraction": qwen_extraction,
#                     "qwen_extracted_speech": qwen_extracted_speech,
#                     "qwen_extracted_tone": qwen_extracted_tone,
#                     "tone_flamingo": tone_flamingo,
#                     "flamingo_raw": flamingo_raw,
#                     "tone_original_flamingo": pending["tone_original_flamingo"],
#                     "flamingo_raw_original": pending["flamingo_raw_original"],
#                     "speech_stats": speech_stats,
#                     "metadata": rec.get("metadata", {}),
#                 }
#                 write_skip(f_skip, wrong_tone_record)
#                 f_wrong.write(json_dumps(wrong_tone_record) + "\n")
#                 print(f"[SKIP] Qwen extracted wrong tone for {sample_id}")
#                 continue

#             if not qwen_extracted_tone:
#                 stats["num_skipped_empty_tone"] += 1
#                 empty_tone_record = {
#                     "id": sample_id,
#                     "index": rec.get("index"),
#                     "source_video": rec.get("source_video"),
#                     "audio_path": rec.get("original_audio_path"),
#                     "selected_audio_path": rec.get("audio_path"),
#                     "reason": "qwen_extracted_empty_tone",
#                     "target_emotion": emotion,
#                     "utterance": annotation_utterance,
#                     "whisper_asr_text": whisper_asr_text,
#                     "whisper_main_segment_text": whisper_main_segment_text,
#                     "whisper_reference_used": primary_speech_reference,
#                     "qwen_extraction": qwen_extraction,
#                     "qwen_extracted_speech": qwen_extracted_speech,
#                     "qwen_extracted_tone": qwen_extracted_tone,
#                     "tone_flamingo": tone_flamingo,
#                     "flamingo_raw": flamingo_raw,
#                     "tone_original_flamingo": pending["tone_original_flamingo"],
#                     "flamingo_raw_original": pending["flamingo_raw_original"],
#                     "speech_stats": speech_stats,
#                     "metadata": rec.get("metadata", {}),
#                 }
#                 write_skip(f_skip, empty_tone_record)
#                 f_wrong.write(json_dumps(empty_tone_record) + "\n")
#                 print(f"[SKIP] Qwen extracted empty tone for {sample_id}")
#                 continue

#             if use_qwen_speech_wer_agreement:
#                 run_wer = should_run_wer_for_language(
#                     whisper_language=whisper_language,
#                     skip_wer_for_non_english=skip_wer_for_non_english,
#                 )

#                 if run_wer:
#                     agreement_ok, qwen_speech_agreement = check_whisper_qwen_speech_wer_agreement(
#                         whisper_text=primary_speech_reference,
#                         qwen_speech=qwen_extracted_speech,
#                         max_wer=max_qwen_speech_wer,
#                         min_sequence_similarity=min_qwen_speech_sequence_similarity,
#                         min_words_for_wer=min_words_for_wer,
#                         skip_missing_qwen_speech=skip_missing_qwen_speech_for_agreement,
#                     )
#                 else:
#                     agreement_ok = True
#                     qwen_speech_agreement = {
#                         "agreement_type": "whisper_vs_qwen_extracted_speech_wer",
#                         "status": "skipped_non_english",
#                         "reason": "wer_agreement_skipped_for_non_english_whisper_language",
#                         "keep": True,
#                         "whisper_language": whisper_language,
#                         "skip_wer_for_non_english": skip_wer_for_non_english,
#                         "whisper_text": primary_speech_reference,
#                         "qwen_extracted_speech": qwen_extracted_speech,
#                     }
#             else:
#                 agreement_ok = True
#                 qwen_speech_agreement = {
#                     "agreement_type": "disabled",
#                     "status": "not_checked",
#                     "reason": "use_qwen_speech_wer_agreement_false",
#                     "keep": True,
#                 }

#             if not agreement_ok:
#                 stats["num_speech_agreement_failed"] += 1
#                 skip_record = {
#                     "id": sample_id,
#                     "index": rec.get("index"),
#                     "source_video": rec.get("source_video"),
#                     "audio_path": rec.get("original_audio_path"),
#                     "selected_audio_path": rec.get("audio_path"),
#                     "reason": "whisper_qwen_speech_agreement_failed",
#                     "qwen_speech_agreement": qwen_speech_agreement,
#                     "whisper_asr_text": whisper_asr_text,
#                     "whisper_main_segment_text": whisper_main_segment_text,
#                     "whisper_reference_used": primary_speech_reference,
#                     "qwen_extracted_speech": qwen_extracted_speech,
#                     "qwen_extracted_tone": qwen_extracted_tone,
#                     "qwen_raw_extraction": qwen_raw_extraction,
#                     "tone_flamingo": tone_flamingo,
#                     "flamingo_raw": flamingo_raw,
#                     "speech_stats": speech_stats,
#                     "metadata": rec.get("metadata", {}),
#                 }
#                 write_skip(f_skip, skip_record)
#                 print(
#                     f"[SKIP] Whisper-Qwen speech disagreement {sample_id}: "
#                     f"wer={qwen_speech_agreement.get('wer')} "
#                     f"sim={qwen_speech_agreement.get('sequence_similarity')} "
#                     f"status={qwen_speech_agreement.get('status')}"
#                 )
#                 continue

#             # Final training policy:
#             # - Speech remains Whisper.
#             # - Tone is strictly Qwen-extracted tone.
#             # - No fallback to Flamingo tone.
#             final_speech = primary_speech_reference
#             final_tone = qwen_extracted_tone
#             final_tone_source = "qwen_extracted_tone"
#             event_utterance = annotation_utterance if annotation_utterance else final_speech

#             event = {
#                 "type": "speech_emotion",
#                 "dataset": dataset_name,
#                 "split": split,
#                 "id": sample_id,
#                 "index": rec.get("index"),
#                 "speaker": "speaker1",
#                 "utterance": event_utterance,
#                 "speech": final_speech,
#                 "tone": final_tone,
#                 "emotion": emotion,
#                 "start": rec.get("start", 0.0),
#                 "end": rec.get("end"),
#             }

#             target_text = build_target_text(event)

#             final_record = {
#                 "id": sample_id,
#                 "dataset": dataset_name,
#                 "split": split,
#                 "source_video": rec.get("source_video"),
#                 "audio_path": rec.get("audio_path"),
#                 "original_audio_path": rec.get("original_audio_path"),
#                 "num_segments": 1,
#                 "emotion": emotion,
#                 "events": [event],
#                 "target_text": target_text,
#                 "qwen_extracted_speech": qwen_extracted_speech,
#                 "qwen_extracted_tone": qwen_extracted_tone,
#                 "final_tone_source": final_tone_source,
#             }

#             if keep_debug_fields:
#                 final_record["debug"] = {
#                     "whisper_asr_text": whisper_asr_text,
#                     "whisper_main_segment_text": whisper_main_segment_text,
#                     "whisper_language": whisper_language,
#                     "whisper_reference_used": primary_speech_reference,
#                     "qwen_extracted_speech": qwen_extracted_speech,
#                     "qwen_extracted_tone": qwen_extracted_tone,
#                     "qwen_raw_extraction": qwen_raw_extraction,
#                     "qwen_speech_agreement": qwen_speech_agreement,
#                     "final_tone_source": final_tone_source,
#                     "tone_flamingo": tone_flamingo,
#                     "flamingo_raw": flamingo_raw,
#                     "tone_original_flamingo": pending["tone_original_flamingo"],
#                     "flamingo_raw_original": pending["flamingo_raw_original"],
#                     "parselmouth_acoustic_summary": acoustic_summary,
#                     "parselmouth_features": acoustic_features,
#                     "speech_stats": speech_stats,
#                     "main_audio_mode": rec.get("main_audio_mode"),
#                     "main_audio_selection_reason": rec.get("main_audio_selection_reason"),
#                     "crop_start_original_audio": rec.get("crop_start_original_audio"),
#                     "crop_end_original_audio": rec.get("crop_end_original_audio"),
#                 }

#             f_out.write(json_dumps(final_record) + "\n")
#             f_debug.write(json_dumps({
#                 "stage": "written",
#                 "id": sample_id,
#                 "index": rec.get("index"),
#                 "target_text": target_text,
#                 "qwen_extracted_speech": qwen_extracted_speech,
#                 "qwen_extracted_tone": qwen_extracted_tone,
#                 "qwen_speech_agreement": qwen_speech_agreement,
#                 "tone_flamingo": tone_flamingo,
#                 "flamingo_raw": flamingo_raw,
#             }) + "\n")
#             stats["num_written"] += 1

#             if stats["num_written"] % 25 == 0:
#                 print(
#                     f"[PASS 2] Written {stats['num_written']} final records | "
#                     f"skipped={sum(v for k, v in stats.items() if k.startswith('num_') and k not in {'num_input', 'num_written'})} | "
#                     f"id={sample_id}"
#                 )

#     cleanup_torch_models(model_llm, tokenizer_llm)

#     print("=" * 80)
#     print("Flamingo + Qwen tone pass complete.")
#     print(f"Saved final JSONL: {output_jsonl}")
#     print(f"Saved skipped log: {skipped_jsonl}")
#     print(f"Saved wrong/empty-tone skipped log: {wrong_tone_jsonl}")
#     print(f"Saved debug JSONL: {debug_jsonl}")
#     print(f"Input: {stats['num_input']}")
#     print(f"Written: {stats['num_written']}")
#     print(f"Bad Whisper: {stats['num_bad_whisper']}")
#     print(f"Missing audio: {stats['num_missing_audio']}")
#     print(f"Flamingo failures: {stats['num_flamingo_failed']}")
#     print(f"Qwen failures: {stats['num_qwen_failed']}")
#     print(f"Skipped wrong tone: {stats['num_skipped_wrong_tone']}")
#     print(f"Skipped empty Qwen tone: {stats['num_skipped_empty_tone']}")
#     print(f"Speech agreement failed: {stats['num_speech_agreement_failed']}")
#     print("=" * 80)

#     return output_jsonl, skipped_jsonl, wrong_tone_jsonl, debug_jsonl


# # ============================================================
# # Run configuration
# # ============================================================

# if __name__ == "__main__":
#     input_jsonl = Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/DFEW_GOLDtesting/dfew_train_intermediate_no_qwen.jsonl")
#     output_root = Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/DFEW_GOLDtesting")

#     if not input_jsonl.exists():
#         raise FileNotFoundError(
#             f"Input JSONL not found: {input_jsonl}\n"
#             "Update input_jsonl to point to your audio-processed records."
#         )

#     build_dfew_mafw_qwen_final_pass(
#         intermediate_jsonl=input_jsonl,
#         output_root=output_root,
#         dataset_name="MAFW",  # change to "DFEW" for DFEW
#         split="train",

#         # If your audio paths are relative, either run from the project root
#         # where they resolve, or set audio_base_dir=Path("/your/project/root").
#         audio_base_dir=None,

#         use_flamingo=True,
#         flamingo_model_id="nvidia/audio-flamingo-next-think-hf",
#         flamingo_max_new_tokens=2048,
#         run_flamingo_on_original_audio=True,

#         use_text_llm_extractor=True,
#         text_llm_model_id="Qwen/Qwen3-14B",
#         qwen_max_new_tokens=2048,
#         qwen_enable_thinking=True,
#         qwen_do_sample=True,
#         qwen_temperature=0.6,
#         qwen_top_p=0.95,
#         qwen_top_k=20,

#         keep_debug_fields=False,

#         use_qwen_speech_wer_agreement=True,
#         max_qwen_speech_wer=0.40,
#         min_qwen_speech_sequence_similarity=0.50,
#         min_words_for_wer=4,
#         skip_missing_qwen_speech_for_agreement=True,
#         skip_wer_for_non_english=True,
#     )

from pathlib import Path
import json
import re

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# DFEW/MAFW tone annotation pipeline
#
# This script consumes the audio-processed JSONL records.
# It DOES run Flamingo on rec["audio_path"] to produce Flamingo raw text,
# then offloads Flamingo, loads Qwen, extracts speech/tone from Flamingo raw,
# applies the Whisper-vs-Qwen-extracted-speech agreement check,
# and writes the final training JSONL.
#
# It does NOT run VAD, Whisper, Parselmouth, soundfile, or video extraction.
# ============================================================


# ============================================================
# Text normalization / agreement helpers
# ============================================================

def normalize_text(text: str) -> str:
    """
    Unicode-aware normalization.

    Keeps letters and numbers from any language.
    """
    text = str(text or "").lower()
    text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
    text = re.sub(r"_+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_text(text: str):
    text = normalize_text(text)
    return [] if not text else text.split()


def json_dumps(x):
    return json.dumps(x, ensure_ascii=False)


def strip_tone_prefix(tone: str) -> str:
    tone = re.sub(r"^\[tone\]\s*:?", "", str(tone), flags=re.IGNORECASE).strip()
    tone = re.sub(r"^tone\s*:?", "", tone, flags=re.IGNORECASE).strip()
    return tone


def looks_like_bad_transcript(text: str):
    """
    Lightweight transcript sanity check.

    Unicode-safe: does not reject valid non-English transcripts simply because
    they contain non-Latin characters. It only catches empty strings, common
    boilerplate/noise phrases, and single English filler tokens.
    """
    raw = str(text or "").strip()
    if not raw:
        return True

    text_norm = normalize_text(raw)
    tokens = tokenize_text(raw)

    if len(tokens) == 0:
        return True

    bad_phrases = {
        "thank you for watching",
        "thanks for watching",
        "thanks for watching this video",
        "subscribe",
        "like and subscribe",
        "music",
        "applause",
        "subtitle",
        "caption",
        "inaudible",
        "no speech",
        "unclear speech",
        "not generated",
    }

    if any(p in text_norm for p in bad_phrases):
        return True

    # Only reject one-token filler words when that token is Latin/English-like.
    # This avoids treating valid one-token non-English utterances as bad.
    if len(tokens) == 1 and re.fullmatch(r"[a-z']+", tokens[0]):
        if tokens[0] in {"uh", "um", "ah", "oh", "hmm", "hm"}:
            return True

    return False


def choose_primary_speech_reference(
    whisper_asr_text: str,
    flamingo_speech: str = "",
):
    """
    Always use Whisper as the speech source.

    Policy:
    - Whisper is the only transcript authority.
    - Flamingo/Qwen speech is never used as transcript fallback.
    - If Whisper is empty/invalid, the sample is skipped.
    """
    whisper = str(whisper_asr_text or "").strip()
    whisper_bad = looks_like_bad_transcript(whisper)

    return {
        "primary_speech": whisper,
        "primary_speech_source": "whisper",
        "speech_reference_policy": "whisper_only",
        "whisper_bad": whisper_bad,
        "flamingo_bad": None,
    }


def is_english_language_code(lang):
    if lang is None:
        return False
    lang = str(lang).strip().lower()
    return lang in {"en", "eng", "english"}


def should_run_wer_for_language(whisper_language, skip_wer_for_non_english: bool = True):
    """
    Decide whether Whisper-vs-Qwen WER should run.
    """
    if not skip_wer_for_non_english:
        return True
    return is_english_language_code(whisper_language)


# ============================================================
# Flamingo Next Think, copied from the MELD tone annotation logic
# ============================================================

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

    text = re.sub(r"^\[tone\]\s*:?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^tone\s*:?", "", text, flags=re.IGNORECASE).strip()

    text = re.sub(
        r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
        "",
        text,
    )
    text = re.sub(r"<\|[\d.]+\|>s?", "", text)

    text = text.strip(" .,\n\t")

    if not text:
        text = "unclear vocal tone"

    return text


@torch.inference_mode()
def generate_flamingo_tone(
    audio_path: Path,
    model,
    processor,
    max_new_tokens: int = 4096,
):
    prompt = (
        "Reason step by step with timestamps before answering. "
        "Listen to the speech and extract the spoken words and vocal tone. "
        "Do not infer the emotion label. "
        "For the tone be descreptive, mention emotional cues such as pitch, loudness, speaking rate, pauses, tension, laughter, pace, delivery,"
        "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
        "Focus on how the words are spoken, not just what is spoken. "
        "Be descriptive but do not add details not supported by the audio. "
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


# ============================================================
# Qwen tone extractor
# ============================================================

def load_text_llm(
    model_id: str = "Qwen/Qwen3-14B",
    dtype=torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    model_llm = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="cuda" if torch.cuda.is_available() else "auto",
        trust_remote_code=True,
    ).eval()

    return model_llm, tokenizer


def _strip_code_fences(text: str) -> str:
    text = str(text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_first_json_object(text: str):
    """
    Extract the first valid JSON object from a model output.

    Robust to code fences, Qwen thinking text, extra text before/after JSON,
    and multiple JSON-like spans.
    """
    text = _strip_code_fences(text)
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


def _normalize_extracted_field(x: str) -> str:
    x = str(x or "").strip()
    x = re.sub(r"^\s*\[(speech|tone)\]\s*:?", "", x, flags=re.IGNORECASE).strip()
    x = re.sub(r"^\s*(speech|tone)\s*:?", "", x, flags=re.IGNORECASE).strip()
    x = x.strip(" \n\t\"'`")
    x = re.sub(r"\s+", " ", x)
    return x.strip()


def is_wrong_tone_output(tone: str) -> bool:
    """
    True only when Qwen explicitly outputs wrong tone.
    """
    x = strip_tone_prefix(str(tone or "")).strip().lower()
    x = re.sub(r"[\s\.!,;:]+$", "", x).strip()
    return x == "wrong tone"


def is_unclear_speech(text: str) -> bool:
    """
    Used only by the optional Whisper-vs-Qwen speech agreement check.
    """
    text_norm = normalize_text(text)
    if not text_norm:
        return True

    unclear_phrases = {
        "unclear speech",
        "no clear speech",
        "speech unclear",
        "inaudible",
        "not generated",
        "unknown",
        "n a",
        "none",
        "not available",
    }
    return text_norm in unclear_phrases or any(p in text_norm for p in unclear_phrases)


@torch.inference_mode()
def extract_speech_tone_from_flamingo_raw_with_qwen(
    flamingo_raw: str,
    model_llm,
    tokenizer,
    max_new_tokens: int = 2048,
    emotion: str = "",
    enable_thinking: bool = True,
    do_sample: bool = True,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
):
    """
    Emotion-aware reusable Qwen extractor adapted from the MELD tone annotation
    script.

    Important policy:
    - Empty Flamingo raw text or invalid/non-JSON Qwen output is extraction failure.
    - Empty tone is returned as "", and the caller skips it.
    - "wrong tone" is returned as-is, and the caller skips it.
    """
    flamingo_raw = str(flamingo_raw or "").strip()
    emotion = str(emotion or "").strip()

    if not flamingo_raw:
        return {
            "speech": "",
            "tone": "",
            "ok": False,
            "reason": "empty_flamingo_raw",
            "qwen_raw": "",
        }

    system_prompt = (
        "You are an affective and emotionally aware extraction model. "
        "Do not invent missing tone or speech."
    )

    user_prompt = f"""
Extract the spoken speech and vocal tone from below.

Return ONLY valid JSON with exactly these keys:
{{
  "speech": "...",
  "tone": "..."
}}

Rules:
- Use the full text, including any <think> trace.
- The speech is the transcript/spoken words if present.
- The speech is usually scattered in segments between quotation marks; concatenate quoted speech spans without repetition.
- Focus on the main speaker only, ignore background laughter or other speakers if present.
- The tone should summarize the vocal/acoustic delivery, not the semantic content.
- The tone description should be one or two concise sentences, strictly around 10 to 30 words in total.
- Focus on the emotional and acoustic cues, including pitch, loudness, pace, pauses, tension, laughter, sighing, crying, shouting, whispering, breathiness, hesitation, trembling, or vocal strain, if present.
- Do not add unnecessary explanation or preamble.
- Do not add details that are not supported by the text.
- If the tone is clearly inconsistent with the given emotion, output "wrong tone" as the tone.


Emotion:
{emotion}

Text:
{flamingo_raw}
""".strip()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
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
        k: v.to(model_llm.device)
        for k, v in model_inputs.items()
    }

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }

    if do_sample:
        generation_kwargs.update({
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        })

    generated_ids = model_llm.generate(
        **model_inputs,
        **generation_kwargs,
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
            "speech": "",
            "tone": "",
            "ok": False,
            "reason": "qwen_output_not_valid_json",
            "qwen_raw": qwen_raw,
        }

    speech = _normalize_extracted_field(obj.get("speech", ""))
    tone = _normalize_extracted_field(obj.get("tone", ""))

    return {
        "speech": speech,
        "tone": tone,
        "ok": True,
        "reason": "ok",
        "qwen_raw": qwen_raw,
    }


# ============================================================
# Whisper-vs-Qwen speech agreement
# ============================================================

def levenshtein_distance(ref_tokens, hyp_tokens):
    """Token-level Levenshtein distance."""
    n = len(ref_tokens)
    m = len(hyp_tokens)

    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if ref_tokens[i - 1] == hyp_tokens[j - 1] else 1
            cur[j] = min(
                prev[j] + 1,        # deletion
                cur[j - 1] + 1,     # insertion
                prev[j - 1] + cost, # substitution
            )
        prev = cur

    return prev[m]


def word_error_rate(ref_text: str, hyp_text: str):
    ref_tokens = tokenize_text(ref_text)
    hyp_tokens = tokenize_text(hyp_text)

    if len(ref_tokens) == 0:
        return 1.0 if len(hyp_tokens) > 0 else 0.0

    dist = levenshtein_distance(ref_tokens, hyp_tokens)
    return dist / max(1, len(ref_tokens))


def sequence_similarity(a_text: str, b_text: str):
    import difflib

    a_norm = normalize_text(a_text)
    b_norm = normalize_text(b_text)

    if not a_norm or not b_norm:
        return 0.0

    return difflib.SequenceMatcher(None, a_norm, b_norm).ratio()


def check_whisper_qwen_speech_wer_agreement(
    whisper_text: str,
    qwen_speech: str,
    max_wer: float = 0.40,
    min_sequence_similarity: float = 0.50,
    min_words_for_wer: int = 4,
    skip_missing_qwen_speech: bool = True,
):
    """
    Compares Whisper reference speech against Qwen-extracted speech from
    Flamingo raw output.

    Policy:
    - If Whisper is empty/bad, skip.
    - If Qwen speech is missing, skip by default.
    - For normal-length references, keep when WER <= max_wer or similarity passes.
    - For very short references, WER is unstable, so use sequence similarity.
    """
    whisper = str(whisper_text or "").strip()
    qwen = str(qwen_speech or "").strip()

    ref_tokens = tokenize_text(whisper)
    hyp_tokens = tokenize_text(qwen)

    wer = word_error_rate(whisper, qwen)
    sim = sequence_similarity(whisper, qwen)

    result = {
        "agreement_type": "whisper_vs_qwen_extracted_speech_wer",
        "whisper_text": whisper,
        "qwen_extracted_speech": qwen,
        "wer": round(float(wer), 4),
        "sequence_similarity": round(float(sim), 4),
        "num_ref_words": len(ref_tokens),
        "num_hyp_words": len(hyp_tokens),
        "max_wer": max_wer,
        "min_sequence_similarity": min_sequence_similarity,
        "min_words_for_wer": min_words_for_wer,
        "skip_missing_qwen_speech": skip_missing_qwen_speech,
    }

    if looks_like_bad_transcript(whisper):
        result["status"] = "bad_whisper_reference"
        result["reason"] = "whisper_reference_is_empty_or_invalid"
        result["keep"] = False
        return False, result

    if is_unclear_speech(qwen):
        result["status"] = "missing_qwen_extracted_speech"
        result["reason"] = "qwen_did_not_extract_speech_from_flamingo_raw"
        result["keep"] = not skip_missing_qwen_speech
        return result["keep"], result

    if len(ref_tokens) < min_words_for_wer:
        ok = sim >= min_sequence_similarity
        result["status"] = "agree_short_reference" if ok else "disagree_short_reference"
        result["reason"] = (
            "short_reference_sequence_similarity_passed"
            if ok else
            "short_reference_sequence_similarity_too_low"
        )
        result["keep"] = ok
        return ok, result

    ok = (wer <= max_wer) or (sim >= min_sequence_similarity)
    result["status"] = "agree" if ok else "substantial_disagreement"
    result["reason"] = (
        "wer_or_sequence_similarity_passed"
        if ok else
        "wer_too_high_and_sequence_similarity_too_low"
    )
    result["keep"] = ok
    return ok, result


# ============================================================
# Target formatting / utilities
# ============================================================

def build_target_text(event):
    tone = strip_tone_prefix(str(event.get("tone", "")).strip())
    if not tone:
        # Should not happen because empty Qwen tone is skipped before writing.
        tone = "unclear vocal tone"

    speech_text = str(event.get("utterance", "")).strip()
    if not speech_text:
        speech_text = str(event.get("speech", "")).strip()
    if not speech_text:
        speech_text = "unclear speech"

    start = float(event.get("start", 0.0) or 0.0)
    end = float(event.get("end", 0.0) or 0.0)

    text = f'[speech] <{event["speaker"]}>: "{speech_text}"'
    text += (
        f' from <|{start:.2f}|>s to <|{end:.2f}|>s, '
        f'[tone] {tone}'
    )

    if event.get("emotion") is not None:
        text += f', [emotion] {event["emotion"]}'

    text += "."
    return text


def cleanup_torch_models(*objs):
    """
    Delete large model objects and clear CUDA cache before loading the next model.
    """
    import gc

    for obj in objs:
        try:
            del obj
        except Exception:
            pass

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def resolve_audio_path(path_value, audio_base_dir: Path | None = None) -> Path:
    """
    Resolve relative audio paths.

    If audio_base_dir is provided and path_value is relative, use
    audio_base_dir / path_value. Otherwise use path_value as-is.
    """
    p = Path(str(path_value or ""))

    if not str(p):
        return p

    if p.is_absolute():
        return p

    if p.exists():
        return p

    if audio_base_dir is not None:
        return Path(audio_base_dir) / p

    return p


def read_jsonl(path: Path):
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def write_skip(f_skip, record: dict):
    f_skip.write(json_dumps(record) + "\n")


# ============================================================
# Main DFEW/MAFW Flamingo + Qwen tone pipeline
# ============================================================

def build_dfew_mafw_qwen_final_pass(
    intermediate_jsonl: Path,
    output_root: Path,
    dataset_name: str,
    split: str = "train",

    audio_base_dir: Path | None = None,

    use_flamingo: bool = True,
    flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",
    flamingo_max_new_tokens: int = 2048,
    run_flamingo_on_original_audio: bool = True,

    use_text_llm_extractor: bool = True,
    text_llm_model_id: str = "Qwen/Qwen3-14B",
    qwen_max_new_tokens: int = 2048,
    qwen_enable_thinking: bool = True,
    qwen_do_sample: bool = True,
    qwen_temperature: float = 0.6,
    qwen_top_p: float = 0.95,
    qwen_top_k: int = 20,

    # Final deterministic agreement check:
    # Whisper reference vs Qwen-extracted speech from Flamingo raw.
    use_qwen_speech_wer_agreement: bool = True,
    max_qwen_speech_wer: float = 0.40,
    min_qwen_speech_sequence_similarity: float = 0.50,
    min_words_for_wer: int = 4,
    skip_missing_qwen_speech_for_agreement: bool = True,
    skip_wer_for_non_english: bool = True,

    # Final JSONL size:
    # False keeps saved training records compact.
    # True keeps a nested debug block for auditing.
    keep_debug_fields: bool = False,
):
    """
    Full tone annotation pass for DFEW/MAFW audio-processed records.

    Steps:
    1. Read the audio-processed JSONL.
    2. Validate the Whisper transcript.
    3. Load Flamingo and run it on rec["audio_path"] to produce:
       - tone_flamingo
       - flamingo_raw
    4. Optionally run Flamingo on rec["original_audio_path"] for audit only.
    5. Offload Flamingo.
    6. Load Qwen.
    7. Extract qwen_extracted_speech/qwen_extracted_tone from flamingo_raw.
    8. Skip when Qwen tone is exactly "wrong tone".
    9. Skip when Qwen tone is empty.
    10. Optionally reject by Whisper-vs-Qwen-extracted-speech WER/similarity.
    11. Write final JSONL with Qwen tone only.

    There is intentionally no Flamingo-tone fallback for final target_text.
    """
    if not use_text_llm_extractor:
        raise ValueError(
            "use_text_llm_extractor=False is not supported in this no-fallback pipeline. "
            "Final tone must come from Qwen; otherwise samples cannot be written safely."
        )

    intermediate_jsonl = Path(intermediate_jsonl)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    output_jsonl = output_root / f"{dataset_name.lower()}_{split}_audio_timeline_qwen_wer.jsonl"
    skipped_jsonl = output_root / f"{dataset_name.lower()}_{split}_qwen_wer_skipped.jsonl"
    wrong_tone_jsonl = output_root / f"{dataset_name.lower()}_{split}_wrong_or_empty_tone_skipped.jsonl"
    debug_jsonl = output_root / f"{dataset_name.lower()}_{split}_flamingo_qwen_debug.jsonl"

    records = read_jsonl(intermediate_jsonl)
    print(f"Loaded audio-processed records: {len(records)}")

    stats = {
        "num_input": len(records),
        "num_flamingo_failed": 0,
        "num_missing_audio": 0,
        "num_bad_whisper": 0,
        "num_qwen_failed": 0,
        "num_skipped_wrong_tone": 0,
        "num_skipped_empty_tone": 0,
        "num_speech_agreement_failed": 0,
        "num_written": 0,
    }

    flamingo_model, flamingo_processor = None, None
    model_llm, tokenizer_llm = None, None

    with (
        output_jsonl.open("w", encoding="utf-8") as f_out,
        skipped_jsonl.open("w", encoding="utf-8") as f_skip,
        wrong_tone_jsonl.open("w", encoding="utf-8") as f_wrong,
        debug_jsonl.open("w", encoding="utf-8") as f_debug,
    ):
        pending_qwen_records = []

        # ------------------------------------------------------------
        # Pass A: Flamingo generation on final selected audio_path
        # ------------------------------------------------------------
        if use_flamingo:
            print("Loading Flamingo...")
            flamingo_model, flamingo_processor = load_flamingo_next(
                model_id=flamingo_model_id,
            )

        for line_idx, rec in enumerate(records):
            sample_id = rec.get("id", line_idx)

            whisper_asr_text = rec.get("whisper_asr_text", "")
            whisper_main_segment_text = rec.get("whisper_main_segment_text", "")
            whisper_text_for_speech_reference = (
                whisper_main_segment_text
                if str(whisper_main_segment_text).strip()
                else whisper_asr_text
            )
            whisper_language = rec.get("whisper_raw_language")

            if looks_like_bad_transcript(whisper_text_for_speech_reference):
                stats["num_bad_whisper"] += 1
                skip_record = {
                    "id": sample_id,
                    "index": rec.get("index"),
                    "source_video": rec.get("source_video"),
                    "audio_path": rec.get("original_audio_path"),
                    "selected_audio_path": rec.get("audio_path"),
                    "reason": "empty_or_invalid_whisper_asr_before_flamingo",
                    "whisper_asr_text": whisper_asr_text,
                    "whisper_main_segment_text": whisper_main_segment_text,
                    "whisper_language": whisper_language,
                    "metadata": rec.get("metadata", {}),
                }
                write_skip(f_skip, skip_record)
                print(f"[SKIP] Empty/invalid Whisper ASR before Flamingo {sample_id}")
                continue

            selected_audio_path = resolve_audio_path(rec.get("audio_path", ""), audio_base_dir)
            if not selected_audio_path.exists():
                stats["num_missing_audio"] += 1
                skip_record = {
                    "id": sample_id,
                    "index": rec.get("index"),
                    "source_video": rec.get("source_video"),
                    "audio_path": rec.get("original_audio_path"),
                    "selected_audio_path": rec.get("audio_path"),
                    "resolved_selected_audio_path": str(selected_audio_path),
                    "reason": "selected_audio_path_missing_before_flamingo",
                    "metadata": rec.get("metadata", {}),
                }
                write_skip(f_skip, skip_record)
                print(f"[SKIP] Missing selected audio for Flamingo {sample_id}: {selected_audio_path}")
                continue

            acoustic_summary = rec.get("parselmouth_acoustic_summary", "acoustic features unavailable")
            acoustic_features = rec.get("parselmouth_features", {})
            speech_stats = rec.get("speech_stats", {})
            emotion = rec.get("emotion")
            annotation_utterance = str(rec.get("utterance", "") or "").strip()

            speech_choice = choose_primary_speech_reference(
                whisper_asr_text=whisper_text_for_speech_reference,
                flamingo_speech="",
            )
            speech_choice["full_whisper_asr_text"] = whisper_asr_text
            speech_choice["whisper_main_segment_text"] = whisper_main_segment_text
            speech_choice["whisper_reference_used"] = whisper_text_for_speech_reference

            primary_speech_reference = speech_choice["primary_speech"]

            if use_flamingo:
                try:
                    tone_flamingo, flamingo_raw = generate_flamingo_tone(
                        audio_path=selected_audio_path,
                        model=flamingo_model,
                        processor=flamingo_processor,
                        max_new_tokens=flamingo_max_new_tokens,
                    )
                except Exception as ex:
                    stats["num_flamingo_failed"] += 1
                    tone_flamingo = ""
                    flamingo_raw = ""
                    skip_record = {
                        "id": sample_id,
                        "index": rec.get("index"),
                        "source_video": rec.get("source_video"),
                        "audio_path": rec.get("original_audio_path"),
                        "selected_audio_path": rec.get("audio_path"),
                        "resolved_selected_audio_path": str(selected_audio_path),
                        "reason": "flamingo_final_audio_failed",
                        "error": str(ex),
                        "whisper_asr_text": whisper_asr_text,
                        "whisper_main_segment_text": whisper_main_segment_text,
                        "metadata": rec.get("metadata", {}),
                    }
                    write_skip(f_skip, skip_record)
                    print(f"[SKIP] Flamingo final-audio failed for {sample_id}: {ex}")
                    continue

                tone_original_flamingo = ""
                flamingo_raw_original = ""
                original_audio_path = resolve_audio_path(rec.get("original_audio_path", ""), audio_base_dir)
                if run_flamingo_on_original_audio and str(original_audio_path) and original_audio_path.exists():
                    try:
                        tone_original_flamingo, flamingo_raw_original = generate_flamingo_tone(
                            audio_path=original_audio_path,
                            model=flamingo_model,
                            processor=flamingo_processor,
                            max_new_tokens=flamingo_max_new_tokens,
                        )
                    except Exception as ex:
                        print(f"[WARN] Flamingo original-audio failed for {sample_id}: {ex}")
                        tone_original_flamingo = ""
                        flamingo_raw_original = ""
            else:
                # Compatibility/debug path only: use pre-existing Flamingo fields.
                # The normal path should keep use_flamingo=True.
                tone_flamingo = str(rec.get("tone_flamingo", "") or "").strip()
                flamingo_raw = str(rec.get("flamingo_raw", "") or "").strip()
                tone_original_flamingo = str(rec.get("tone_original_flamingo", "") or "").strip()
                flamingo_raw_original = str(rec.get("flamingo_raw_original", "") or "").strip()

            if not str(flamingo_raw or "").strip():
                stats["num_flamingo_failed"] += 1
                skip_record = {
                    "id": sample_id,
                    "index": rec.get("index"),
                    "source_video": rec.get("source_video"),
                    "audio_path": rec.get("original_audio_path"),
                    "selected_audio_path": rec.get("audio_path"),
                    "resolved_selected_audio_path": str(selected_audio_path),
                    "reason": "empty_flamingo_raw_after_generation",
                    "tone_flamingo": tone_flamingo,
                    "whisper_asr_text": whisper_asr_text,
                    "whisper_main_segment_text": whisper_main_segment_text,
                    "metadata": rec.get("metadata", {}),
                }
                write_skip(f_skip, skip_record)
                print(f"[SKIP] Empty Flamingo raw after generation for {sample_id}")
                continue

            pending_qwen_records.append({
                "line_idx": line_idx,
                "rec": rec,
                "sample_id": sample_id,
                "selected_audio_path": selected_audio_path,
                "whisper_asr_text": whisper_asr_text,
                "whisper_main_segment_text": whisper_main_segment_text,
                "whisper_language": whisper_language,
                "primary_speech_reference": primary_speech_reference,
                "speech_choice": speech_choice,
                "emotion": emotion,
                "annotation_utterance": annotation_utterance,
                "tone_flamingo": tone_flamingo,
                "flamingo_raw": flamingo_raw,
                "tone_original_flamingo": tone_original_flamingo,
                "flamingo_raw_original": flamingo_raw_original,
                "acoustic_summary": acoustic_summary,
                "acoustic_features": acoustic_features,
                "speech_stats": speech_stats,
            })

            f_debug.write(json_dumps({
                "stage": "flamingo_done",
                "id": sample_id,
                "index": rec.get("index"),
                "selected_audio_path": str(selected_audio_path),
                "tone_flamingo": tone_flamingo,
                "flamingo_raw": flamingo_raw,
                "tone_original_flamingo": tone_original_flamingo,
                "flamingo_raw_original": flamingo_raw_original,
            }) + "\n")

            if len(pending_qwen_records) % 25 == 0:
                print(f"[FLAMINGO] Prepared {len(pending_qwen_records)} records for Qwen | id={sample_id}")

        # ------------------------------------------------------------
        # Offload Flamingo before loading Qwen, matching MELD design
        # ------------------------------------------------------------
        print(f"Deferred Qwen extraction records: {len(pending_qwen_records)}")

        if flamingo_model is not None:
            print("Offloading Flamingo before loading Qwen...")
            del flamingo_model
            flamingo_model = None
        if flamingo_processor is not None:
            del flamingo_processor
            flamingo_processor = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        # ------------------------------------------------------------
        # Pass B: Qwen extraction + agreement + final output
        # ------------------------------------------------------------
        print("Loading Qwen/text LLM after Flamingo offload...")
        model_llm, tokenizer_llm = load_text_llm(
            model_id=text_llm_model_id,
        )

        for pending in pending_qwen_records:
            rec = pending["rec"]
            sample_id = pending["sample_id"]
            whisper_asr_text = pending["whisper_asr_text"]
            whisper_main_segment_text = pending["whisper_main_segment_text"]
            whisper_language = pending["whisper_language"]
            primary_speech_reference = pending["primary_speech_reference"]
            emotion = pending["emotion"]
            annotation_utterance = pending["annotation_utterance"]
            tone_flamingo = pending["tone_flamingo"]
            flamingo_raw = pending["flamingo_raw"]
            acoustic_summary = pending["acoustic_summary"]
            acoustic_features = pending["acoustic_features"]
            speech_stats = pending["speech_stats"]

            try:
                qwen_extraction = extract_speech_tone_from_flamingo_raw_with_qwen(
                    flamingo_raw=flamingo_raw,
                    emotion=emotion,
                    model_llm=model_llm,
                    tokenizer=tokenizer_llm,
                    max_new_tokens=qwen_max_new_tokens,
                    enable_thinking=qwen_enable_thinking,
                    do_sample=qwen_do_sample,
                    temperature=qwen_temperature,
                    top_p=qwen_top_p,
                    top_k=qwen_top_k,
                )
            except Exception as ex:
                print(f"[WARN] Qwen extraction failed for {sample_id}: {ex}")
                qwen_extraction = {
                    "speech": "",
                    "tone": "",
                    "ok": False,
                    "reason": "qwen_extraction_failed",
                    "error": str(ex),
                    "qwen_raw": "",
                }

            if not qwen_extraction.get("ok", False):
                stats["num_qwen_failed"] += 1
                skip_record = {
                    "id": sample_id,
                    "index": rec.get("index"),
                    "source_video": rec.get("source_video"),
                    "audio_path": rec.get("original_audio_path"),
                    "selected_audio_path": rec.get("audio_path"),
                    "reason": qwen_extraction.get("reason", "qwen_extraction_failed"),
                    "qwen_extraction": qwen_extraction,
                    "whisper_asr_text": whisper_asr_text,
                    "whisper_main_segment_text": whisper_main_segment_text,
                    "tone_flamingo": tone_flamingo,
                    "flamingo_raw": flamingo_raw,
                    "metadata": rec.get("metadata", {}),
                }
                write_skip(f_skip, skip_record)
                print(f"[SKIP] Qwen extraction failed for {sample_id}: {qwen_extraction.get('reason')}")
                continue

            qwen_extracted_speech = qwen_extraction.get("speech", "").strip()
            qwen_extracted_tone = qwen_extraction.get("tone", "").strip()
            qwen_raw_extraction = qwen_extraction.get("qwen_raw", "")

            if is_wrong_tone_output(qwen_extracted_tone):
                stats["num_skipped_wrong_tone"] += 1
                wrong_tone_record = {
                    "id": sample_id,
                    "index": rec.get("index"),
                    "source_video": rec.get("source_video"),
                    "audio_path": rec.get("original_audio_path"),
                    "selected_audio_path": rec.get("audio_path"),
                    "reason": "qwen_extracted_wrong_tone",
                    "target_emotion": emotion,
                    "utterance": annotation_utterance,
                    "whisper_asr_text": whisper_asr_text,
                    "whisper_main_segment_text": whisper_main_segment_text,
                    "whisper_reference_used": primary_speech_reference,
                    "qwen_extraction": qwen_extraction,
                    "qwen_extracted_speech": qwen_extracted_speech,
                    "qwen_extracted_tone": qwen_extracted_tone,
                    "tone_flamingo": tone_flamingo,
                    "flamingo_raw": flamingo_raw,
                    "tone_original_flamingo": pending["tone_original_flamingo"],
                    "flamingo_raw_original": pending["flamingo_raw_original"],
                    "speech_stats": speech_stats,
                    "metadata": rec.get("metadata", {}),
                }
                write_skip(f_skip, wrong_tone_record)
                f_wrong.write(json_dumps(wrong_tone_record) + "\n")
                print(f"[SKIP] Qwen extracted wrong tone for {sample_id}")
                continue

            if not qwen_extracted_tone:
                stats["num_skipped_empty_tone"] += 1
                empty_tone_record = {
                    "id": sample_id,
                    "index": rec.get("index"),
                    "source_video": rec.get("source_video"),
                    "audio_path": rec.get("original_audio_path"),
                    "selected_audio_path": rec.get("audio_path"),
                    "reason": "qwen_extracted_empty_tone",
                    "target_emotion": emotion,
                    "utterance": annotation_utterance,
                    "whisper_asr_text": whisper_asr_text,
                    "whisper_main_segment_text": whisper_main_segment_text,
                    "whisper_reference_used": primary_speech_reference,
                    "qwen_extraction": qwen_extraction,
                    "qwen_extracted_speech": qwen_extracted_speech,
                    "qwen_extracted_tone": qwen_extracted_tone,
                    "tone_flamingo": tone_flamingo,
                    "flamingo_raw": flamingo_raw,
                    "tone_original_flamingo": pending["tone_original_flamingo"],
                    "flamingo_raw_original": pending["flamingo_raw_original"],
                    "speech_stats": speech_stats,
                    "metadata": rec.get("metadata", {}),
                }
                write_skip(f_skip, empty_tone_record)
                f_wrong.write(json_dumps(empty_tone_record) + "\n")
                print(f"[SKIP] Qwen extracted empty tone for {sample_id}")
                continue

            if use_qwen_speech_wer_agreement:
                run_wer = should_run_wer_for_language(
                    whisper_language=whisper_language,
                    skip_wer_for_non_english=skip_wer_for_non_english,
                )

                if run_wer:
                    agreement_ok, qwen_speech_agreement = check_whisper_qwen_speech_wer_agreement(
                        whisper_text=primary_speech_reference,
                        qwen_speech=qwen_extracted_speech,
                        max_wer=max_qwen_speech_wer,
                        min_sequence_similarity=min_qwen_speech_sequence_similarity,
                        min_words_for_wer=min_words_for_wer,
                        skip_missing_qwen_speech=skip_missing_qwen_speech_for_agreement,
                    )
                else:
                    agreement_ok = True
                    qwen_speech_agreement = {
                        "agreement_type": "whisper_vs_qwen_extracted_speech_wer",
                        "status": "skipped_non_english",
                        "reason": "wer_agreement_skipped_for_non_english_whisper_language",
                        "keep": True,
                        "whisper_language": whisper_language,
                        "skip_wer_for_non_english": skip_wer_for_non_english,
                        "whisper_text": primary_speech_reference,
                        "qwen_extracted_speech": qwen_extracted_speech,
                    }
            else:
                agreement_ok = True
                qwen_speech_agreement = {
                    "agreement_type": "disabled",
                    "status": "not_checked",
                    "reason": "use_qwen_speech_wer_agreement_false",
                    "keep": True,
                }

            if not agreement_ok:
                stats["num_speech_agreement_failed"] += 1
                skip_record = {
                    "id": sample_id,
                    "index": rec.get("index"),
                    "source_video": rec.get("source_video"),
                    "audio_path": rec.get("original_audio_path"),
                    "selected_audio_path": rec.get("audio_path"),
                    "reason": "whisper_qwen_speech_agreement_failed",
                    "qwen_speech_agreement": qwen_speech_agreement,
                    "whisper_asr_text": whisper_asr_text,
                    "whisper_main_segment_text": whisper_main_segment_text,
                    "whisper_reference_used": primary_speech_reference,
                    "qwen_extracted_speech": qwen_extracted_speech,
                    "qwen_extracted_tone": qwen_extracted_tone,
                    "qwen_raw_extraction": qwen_raw_extraction,
                    "tone_flamingo": tone_flamingo,
                    "flamingo_raw": flamingo_raw,
                    "speech_stats": speech_stats,
                    "metadata": rec.get("metadata", {}),
                }
                write_skip(f_skip, skip_record)
                print(
                    f"[SKIP] Whisper-Qwen speech disagreement {sample_id}: "
                    f"wer={qwen_speech_agreement.get('wer')} "
                    f"sim={qwen_speech_agreement.get('sequence_similarity')} "
                    f"status={qwen_speech_agreement.get('status')}"
                )
                continue

            # Final training policy:
            # - Speech remains Whisper.
            # - Tone is strictly Qwen-extracted tone.
            # - No fallback to Flamingo tone.
            final_speech = primary_speech_reference
            final_tone = qwen_extracted_tone
            final_tone_source = "qwen_extracted_tone"
            event_utterance = annotation_utterance if annotation_utterance else final_speech

            event = {
                "type": "speech_emotion",
                "dataset": dataset_name,
                "split": split,
                "id": sample_id,
                "index": rec.get("index"),
                "speaker": "speaker1",
                "utterance": event_utterance,
                "speech": final_speech,
                "tone": final_tone,
                "emotion": emotion,
                "start": rec.get("start", 0.0),
                "end": rec.get("end"),
            }

            target_text = build_target_text(event)

            final_record = {
                "id": sample_id,
                "dataset": dataset_name,
                "split": split,
                "source_video": rec.get("source_video"),
                "audio_path": rec.get("audio_path"),
                "original_audio_path": rec.get("original_audio_path"),
                "num_segments": 1,
                "emotion": emotion,
                "events": [event],
                "target_text": target_text,
                "qwen_extracted_speech": qwen_extracted_speech,
                "qwen_extracted_tone": qwen_extracted_tone,
                "final_tone_source": final_tone_source,
            }

            if keep_debug_fields:
                final_record["debug"] = {
                    "whisper_asr_text": whisper_asr_text,
                    "whisper_main_segment_text": whisper_main_segment_text,
                    "whisper_language": whisper_language,
                    "whisper_reference_used": primary_speech_reference,
                    "qwen_extracted_speech": qwen_extracted_speech,
                    "qwen_extracted_tone": qwen_extracted_tone,
                    "qwen_raw_extraction": qwen_raw_extraction,
                    "qwen_speech_agreement": qwen_speech_agreement,
                    "final_tone_source": final_tone_source,
                    "tone_flamingo": tone_flamingo,
                    "flamingo_raw": flamingo_raw,
                    "tone_original_flamingo": pending["tone_original_flamingo"],
                    "flamingo_raw_original": pending["flamingo_raw_original"],
                    "parselmouth_acoustic_summary": acoustic_summary,
                    "parselmouth_features": acoustic_features,
                    "speech_stats": speech_stats,
                    "main_audio_mode": rec.get("main_audio_mode"),
                    "main_audio_selection_reason": rec.get("main_audio_selection_reason"),
                    "crop_start_original_audio": rec.get("crop_start_original_audio"),
                    "crop_end_original_audio": rec.get("crop_end_original_audio"),
                }

            f_out.write(json_dumps(final_record) + "\n")
            f_debug.write(json_dumps({
                "stage": "written",
                "id": sample_id,
                "index": rec.get("index"),
                "target_text": target_text,
                "qwen_extracted_speech": qwen_extracted_speech,
                "qwen_extracted_tone": qwen_extracted_tone,
                "qwen_speech_agreement": qwen_speech_agreement,
                "tone_flamingo": tone_flamingo,
                "flamingo_raw": flamingo_raw,
            }) + "\n")
            stats["num_written"] += 1

            if stats["num_written"] % 25 == 0:
                print(
                    f"[PASS 2] Written {stats['num_written']} final records | "
                    f"skipped={sum(v for k, v in stats.items() if k.startswith('num_') and k not in {'num_input', 'num_written'})} | "
                    f"id={sample_id}"
                )

    cleanup_torch_models(model_llm, tokenizer_llm)

    print("=" * 80)
    print("Flamingo + Qwen tone pass complete.")
    print(f"Saved final JSONL: {output_jsonl}")
    print(f"Saved skipped log: {skipped_jsonl}")
    print(f"Saved wrong/empty-tone skipped log: {wrong_tone_jsonl}")
    print(f"Saved debug JSONL: {debug_jsonl}")
    print(f"Input: {stats['num_input']}")
    print(f"Written: {stats['num_written']}")
    print(f"Bad Whisper: {stats['num_bad_whisper']}")
    print(f"Missing audio: {stats['num_missing_audio']}")
    print(f"Flamingo failures: {stats['num_flamingo_failed']}")
    print(f"Qwen failures: {stats['num_qwen_failed']}")
    print(f"Skipped wrong tone: {stats['num_skipped_wrong_tone']}")
    print(f"Skipped empty Qwen tone: {stats['num_skipped_empty_tone']}")
    print(f"Speech agreement failed: {stats['num_speech_agreement_failed']}")
    print("=" * 80)

    return output_jsonl, skipped_jsonl, wrong_tone_jsonl, debug_jsonl


# ============================================================
# Run configuration
# ============================================================

if __name__ == "__main__":
    input_jsonl = Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/MAFW_GOLD/mafw_train_intermediate_no_qwen.jsonl")
    output_root = Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/MAFW_GOLD")

    if not input_jsonl.exists():
        raise FileNotFoundError(
            f"Input JSONL not found: {input_jsonl}\n"
            "Update input_jsonl to point to your audio-processed records."
        )

    build_dfew_mafw_qwen_final_pass(
        intermediate_jsonl=input_jsonl,
        output_root=output_root,
        dataset_name="MAFW",  # change to "DFEW" for DFEW/MAFW
        split="train",

        # If your audio paths are relative, either run from the project root
        # where they resolve, or set audio_base_dir=Path("/your/project/root").
        audio_base_dir=None,

        use_flamingo=True,
        flamingo_model_id="nvidia/audio-flamingo-next-think-hf",
        flamingo_max_new_tokens=2048,
        run_flamingo_on_original_audio=True,

        use_text_llm_extractor=True,
        text_llm_model_id="Qwen/Qwen3-14B",
        qwen_max_new_tokens=2048,
        qwen_enable_thinking=True,
        qwen_do_sample=True,
        qwen_temperature=0.6,
        qwen_top_p=0.95,
        qwen_top_k=20,

        keep_debug_fields=False,

        use_qwen_speech_wer_agreement=True,
        max_qwen_speech_wer=0.40,
        min_qwen_speech_sequence_similarity=0.50,
        min_words_for_wer=4,
        skip_missing_qwen_speech_for_agreement=True,
        skip_wer_for_non_english=True,
    )
