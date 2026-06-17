# # from pathlib import Path
# # import json
# # import re
# # import subprocess

# # import numpy as np
# # import pandas as pd
# # import soundfile as sf
# # import torch

# # from transformers import AutoTokenizer, AutoModelForCausalLM


# # def make_safe_id(x: str) -> str:
# #     x = str(x)
# #     x = Path(x).stem
# #     x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
# #     return x


# # def safe_get(row, possible_keys, default=None):
# #     for key in possible_keys:
# #         if key in row and pd.notna(row[key]):
# #             return row[key]
# #     return default


# # def find_video_path(video_root: Path, video_name: str):
# #     video_name = str(video_name)

# #     candidates = [
# #         video_root / video_name,
# #         video_root / f"{video_name}.mp4",
# #         video_root / f"{video_name}.avi",
# #         video_root / f"{video_name}.mov",
# #         video_root / f"{video_name}.mkv",
# #         video_root / f"{video_name}.webm",
# #     ]

# #     for path in candidates:
# #         if path.exists():
# #             return path

# #     stem = Path(video_name).stem
# #     video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# #     for m in video_root.rglob(f"{stem}.*"):
# #         if m.suffix.lower() in video_exts:
# #             return m

# #     return None


# # def extract_audio(video_path: Path, wav_path: Path, sr: int = 16000, overwrite: bool = False):
# #     wav_path.parent.mkdir(parents=True, exist_ok=True)

# #     if wav_path.exists() and not overwrite:
# #         return True

# #     cmd = [
# #         "ffmpeg", "-y",
# #         "-i", str(video_path),
# #         "-vn",
# #         "-ac", "1",
# #         "-ar", str(sr),
# #         str(wav_path),
# #     ]

# #     try:
# #         subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
# #         return wav_path.exists()
# #     except subprocess.CalledProcessError:
# #         return False


# # def rms_db(y: np.ndarray, eps: float = 1e-8) -> float:
# #     if y is None or len(y) == 0:
# #         return -100.0
# #     rms = np.sqrt(np.mean(y ** 2))
# #     return float(20 * np.log10(rms + eps))


# # def peak_db(y: np.ndarray, eps: float = 1e-8) -> float:
# #     if y is None or len(y) == 0:
# #         return -100.0
# #     peak = np.max(np.abs(y))
# #     return float(20 * np.log10(peak + eps))


# # def summarize_speech_segments(speech_timestamps_sec, duration: float):
# #     segment_durations = [
# #         max(0.0, seg["end"] - seg["start"])
# #         for seg in speech_timestamps_sec
# #     ]

# #     total_speech_duration = float(sum(segment_durations))
# #     longest_speech_segment = float(max(segment_durations)) if segment_durations else 0.0
# #     speech_ratio = float(total_speech_duration / duration) if duration > 0 else 0.0

# #     return {
# #         "num_speech_segments": len(segment_durations),
# #         "total_speech_duration": round(total_speech_duration, 3),
# #         "longest_speech_segment": round(longest_speech_segment, 3),
# #         "speech_ratio": round(speech_ratio, 4),
# #     }


# # def should_keep_audio(
# #     duration: float,
# #     y_original: np.ndarray,
# #     y_speech: np.ndarray,
# #     speech_timestamps_sec,
# #     min_clip_duration_sec: float = 0.7,
# #     min_total_speech_sec: float = 0.8,
# #     min_longest_segment_sec: float = 0.5,
# #     min_speech_ratio: float = 0.08,
# #     max_speech_ratio: float | None = None,
# #     min_speech_rms_db: float = -45.0,
# #     min_speech_peak_db: float = -35.0,
# # ):
# #     speech_stats = summarize_speech_segments(speech_timestamps_sec, duration)

# #     energy_stats = {
# #         "original_rms_db": round(rms_db(y_original), 2),
# #         "speech_rms_db": round(rms_db(y_speech), 2),
# #         "speech_peak_db": round(peak_db(y_speech), 2),
# #     }

# #     stats = {
# #         **speech_stats,
# #         **energy_stats,
# #         "duration": round(duration, 3),
# #     }

# #     if duration < min_clip_duration_sec:
# #         return False, "clip_too_short", stats

# #     if speech_stats["total_speech_duration"] < min_total_speech_sec:
# #         return False, "too_little_total_speech", stats

# #     if speech_stats["longest_speech_segment"] < min_longest_segment_sec:
# #         return False, "speech_too_fragmented", stats

# #     if speech_stats["speech_ratio"] < min_speech_ratio:
# #         return False, "speech_ratio_too_low", stats

# #     if max_speech_ratio is not None and speech_stats["speech_ratio"] > max_speech_ratio:
# #         return False, "speech_ratio_too_high", stats

# #     if energy_stats["speech_rms_db"] < min_speech_rms_db:
# #         return False, "speech_too_quiet_rms", stats

# #     if energy_stats["speech_peak_db"] < min_speech_peak_db:
# #         return False, "speech_too_quiet_peak", stats

# #     return True, "keep", stats


# # def load_silero_vad():
# #     model, utils = torch.hub.load(
# #         repo_or_dir="snakers4/silero-vad",
# #         model="silero_vad",
# #         trust_repo=True,
# #     )

# #     (
# #         get_speech_timestamps,
# #         save_audio,
# #         read_audio,
# #         VADIterator,
# #         collect_chunks,
# #     ) = utils

# #     return model, get_speech_timestamps, read_audio


# # def get_speech_region_silero(
# #     wav_path: Path,
# #     model,
# #     get_speech_timestamps,
# #     read_audio,
# #     sr: int = 16000,
# #     threshold: float = 0.35,
# #     min_speech_duration_ms: int = 300,
# #     min_silence_duration_ms: int = 500,
# #     speech_pad_ms: int = 100,
# # ):
# #     wav = read_audio(str(wav_path), sampling_rate=sr)

# #     speech_timestamps = get_speech_timestamps(
# #         wav,
# #         model,
# #         sampling_rate=sr,
# #         threshold=threshold,
# #         min_speech_duration_ms=min_speech_duration_ms,
# #         min_silence_duration_ms=min_silence_duration_ms,
# #         speech_pad_ms=speech_pad_ms,
# #     )

# #     if len(speech_timestamps) == 0:
# #         return None

# #     start_sample = speech_timestamps[0]["start"]
# #     end_sample = speech_timestamps[-1]["end"]
# #     y_speech = wav[start_sample:end_sample]

# #     if y_speech.numel() == 0:
# #         return None

# #     speech_timestamps_sec = [
# #         {
# #             "start": round(seg["start"] / sr, 3),
# #             "end": round(seg["end"] / sr, 3),
# #         }
# #         for seg in speech_timestamps
# #     ]

# #     return (
# #         y_speech.cpu().numpy().astype(np.float32),
# #         start_sample / sr,
# #         end_sample / sr,
# #         speech_timestamps_sec,
# #     )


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


# # def clean_model_output(text: str) -> str:
# #     text = str(text).strip()

# #     text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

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


# # def strip_timestamps(text: str) -> str:
# #     text = re.sub(
# #         r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
# #         "",
# #         text,
# #         flags=re.IGNORECASE,
# #     )
# #     text = re.sub(r"<\|[\d.]+\|>s?", "", text)
# #     return text.strip(" .,\n\t")


# # def extract_speech_and_tone(text: str):
# #     text = clean_model_output(text)

# #     speech = ""
# #     tone = ""

# #     speech_match = re.search(
# #         r"\[speech\]\s*:?\s*(.*?)(?=\[tone\]\s*:?|$)",
# #         text,
# #         flags=re.IGNORECASE | re.DOTALL,
# #     )

# #     tone_match = re.search(
# #         r"\[tone\]\s*:?\s*(.*)",
# #         text,
# #         flags=re.IGNORECASE | re.DOTALL,
# #     )

# #     if speech_match:
# #         speech = speech_match.group(1).strip(" .,\n\t")

# #     if tone_match:
# #         tone = tone_match.group(1).strip(" .,\n\t")

# #     speech = strip_timestamps(speech)
# #     tone = strip_timestamps(tone)

# #     if not speech:
# #         speech = "unclear speech"

# #     if not tone:
# #         tone = "unclear vocal tone"

# #     return speech, tone


# # @torch.inference_mode()
# # def generate_flamingo_speech_and_tone(
# #     audio_path: Path,
# #     model,
# #     processor,
# #     max_new_tokens: int = 1024,
# # ):
# #     prompt = (
# #         "Reason step by step with timestamps before answering. "
# #         "Listen to the first speaker's speech, extract the speech transcript, vocal tone and delivery. "
# #         "Do not infer the emotion label. "
# #         "For [Tone], mention pitch, loudness, speaking rate, pauses, tension, laughter, "
# #         "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
# #         "If there is no clear tone say [Tone]: unclear vocal tone. "
# #         "Final answer after thinking must be exactly in this format: "
# #         "[Speech]: transcript, [Tone]: description."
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

# #     speech, tone = extract_speech_and_tone(output)
# #     return speech, tone, output


# # def load_tone_extractor_llm(
# #     model_id: str = "Qwen/Qwen2.5-14B-Instruct",
# #     dtype=torch.bfloat16,
# # ):
# #     tokenizer = AutoTokenizer.from_pretrained(model_id)

# #     model_llm = AutoModelForCausalLM.from_pretrained(
# #         model_id,
# #         torch_dtype=dtype,
# #         device_map="cuda",
# #     ).eval()

# #     return model_llm, tokenizer


# # @torch.inference_mode()
# # def extract_speech_and_tone_with_llm(
# #     text: str,
# #     model_llm,
# #     tokenizer,
# #     max_new_tokens: int = 80,
# # ):
# #     prompt = f"""
# # You are a speech and tone extractor.

# # Extract the speech transcript and vocal tone description from the text.

# # Rules:
# # - If there are two speakers, focus on speaker_1 or the first speaker.
# # - Stay true to the text.
# # - Do not infer emotion labels.
# # - Do not add information that is not explicitly mentioned.
# # - If the text says the speech is unclear, output [Speech]: unclear speech, [Tone]: unclear vocal tone.
# # - Be concise but descriptive.
# # - Put the final output exactly in this format:
# # [Speech]: transcript, [Tone]: description.

# # Input:
# # {text}

# # Output:
# # """

# #     messages = [{"role": "user", "content": prompt}]

# #     formatted_prompt = tokenizer.apply_chat_template(
# #         messages,
# #         tokenize=False,
# #         add_generation_prompt=True,
# #     )

# #     inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model_llm.device)

# #     output = model_llm.generate(
# #         **inputs,
# #         max_new_tokens=max_new_tokens,
# #         do_sample=False,
# #     )

# #     completion = output[:, inputs["input_ids"].shape[1]:]
# #     decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

# #     speech, tone = extract_speech_and_tone(decoded)
# #     return speech, tone, decoded


# # def load_annotations(annotation_path: Path):
# #     if annotation_path.suffix.lower() == ".txt":
# #         df = pd.read_csv(
# #             annotation_path,
# #             sep=r"\s+",
# #             header=None,
# #             names=["video", "emotion"],
# #             engine="python",
# #         )
# #     else:
# #         df = pd.read_csv(annotation_path)

# #     return df


# # def build_target_text(event):
# #     tone = event.get("tone", "").strip()
# #     tone = re.sub(r"^\[tone\]\s*:?", "", tone, flags=re.IGNORECASE).strip()

# #     if not tone:
# #         tone = "unclear vocal tone"

# #     speech_text = str(event.get("utterance", "")).strip()

# #     if not speech_text:
# #         speech_text = str(event.get("speech", "")).strip()

# #     if not speech_text:
# #         speech_text = "unclear speech"

# #     text = f'[speech] <{event["speaker"]}>: "{speech_text}"'

# #     text += (
# #         f' from <|{event["start"]:.2f}|>s to <|{event["end"]:.2f}|>s, '
# #         f'[tone] {tone}'
# #     )

# #     if event.get("emotion") is not None:
# #         text += f', [emotion] {event["emotion"]}'

# #     text += "."
# #     return text


# # def build_video_emotion_audio_timeline(
# #     dataset_name: str,
# #     annotation_csv: Path,
# #     video_root: Path,
# #     output_root: Path,
# #     split: str = "train",
# #     sr: int = 16000,

# #     video_column_candidates=(
# #         "video",
# #         "video_name",
# #         "file",
# #         "file_name",
# #         "path",
# #         "clip",
# #         "clip_name",
# #     ),
# #     id_column_candidates=(
# #         "id",
# #         "video_id",
# #         "clip_id",
# #         "name",
# #         "video_name",
# #     ),
# #     text_column_candidates=(
# #         "text",
# #         "caption",
# #         "description",
# #         "utterance",
# #         "transcript",
# #         "english_description",
# #         "description_en",
# #     ),
# #     emotion_column_candidates=(
# #         "emotion",
# #         "label",
# #         "expression",
# #         "category",
# #         "single_label",
# #         "compound_label",
# #     ),

# #     max_samples: int | None = None,

# #     vad_threshold: float = 0.35,
# #     min_speech_duration_ms: int = 300,
# #     min_silence_duration_ms: int = 500,
# #     speech_pad_ms: int = 100,

# #     enable_speech_filtering: bool = True,
# #     min_clip_duration_sec: float = 0.7,
# #     min_total_speech_sec: float = 0.8,
# #     min_longest_segment_sec: float = 0.5,
# #     min_speech_ratio: float = 0.08,
# #     max_speech_ratio: float | None = None,
# #     min_speech_rms_db: float = -45.0,
# #     min_speech_peak_db: float = -35.0,

# #     use_flamingo: bool = True,
# #     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

# #     use_tone_extractor_llm: bool = False,
# #     tone_extractor_model_id: str = "Qwen/Qwen2.5-14B-Instruct",

# #     overwrite_audio: bool = False,
# # ):
# #     output_root.mkdir(parents=True, exist_ok=True)

# #     output_audio_dir = output_root / "audio"
# #     output_trimmed_dir = output_root / "trimmed_speech"

# #     output_jsonl = output_root / f"{dataset_name.lower()}_{split}_audio_timeline.jsonl"
# #     skipped_jsonl = output_root / f"{dataset_name.lower()}_{split}_skipped.jsonl"

# #     output_audio_dir.mkdir(parents=True, exist_ok=True)
# #     output_trimmed_dir.mkdir(parents=True, exist_ok=True)

# #     df = load_annotations(annotation_csv)

# #     print("Columns:", list(df.columns))
# #     print("Number of rows:", len(df))

# #     vad_model, get_speech_timestamps, read_audio = load_silero_vad()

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

# #     n = len(df) if max_samples is None else min(max_samples, len(df))

# #     kept_count = 0
# #     skipped_count = 0

# #     with output_jsonl.open("w", encoding="utf-8") as f_out, skipped_jsonl.open("w", encoding="utf-8") as f_skip:
# #         for idx in range(n):
# #             row = df.iloc[idx].to_dict()

# #             video_name = safe_get(row, video_column_candidates, default=None)

# #             if video_name is None:
# #                 video_name = safe_get(
# #                     row,
# #                     id_column_candidates,
# #                     default=f"sample_{idx}",
# #                 )

# #             video_path = find_video_path(video_root, str(video_name))
# #             if video_path is None:
# #                 skipped_count += 1
# #                 skip_record = {
# #                     "index": idx,
# #                     "id": str(video_name),
# #                     "reason": "missing_video",
# #                     "metadata": row,
# #                 }
# #                 f_skip.write(json.dumps(skip_record, ensure_ascii=False) + "\n")
# #                 print(f"Missing video for row {idx}: {video_name}")
# #                 continue

# #             sample_id_raw = safe_get(
# #                 row,
# #                 id_column_candidates,
# #                 default=Path(video_path).stem,
# #             )
# #             sample_id = make_safe_id(sample_id_raw)

# #             utterance = safe_get(row, text_column_candidates, default="")
# #             utterance = "" if utterance is None else str(utterance).strip()

# #             emotion = safe_get(row, emotion_column_candidates, default=None)

# #             wav_path = output_audio_dir / f"{sample_id}.wav"
# #             trimmed_wav_path = output_trimmed_dir / f"{sample_id}_speech.wav"

# #             ok = extract_audio(
# #                 video_path=video_path,
# #                 wav_path=wav_path,
# #                 sr=sr,
# #                 overwrite=overwrite_audio,
# #             )

# #             if not ok:
# #                 skipped_count += 1
# #                 skip_record = {
# #                     "index": idx,
# #                     "id": sample_id,
# #                     "source_video": str(video_path),
# #                     "reason": "audio_extraction_failed",
# #                     "metadata": row,
# #                 }
# #                 f_skip.write(json.dumps(skip_record, ensure_ascii=False) + "\n")
# #                 print(f"Audio extraction failed: {video_path}")
# #                 continue

# #             try:
# #                 y_original, read_sr = sf.read(wav_path, dtype="float32")
# #             except Exception as ex:
# #                 skipped_count += 1
# #                 skip_record = {
# #                     "index": idx,
# #                     "id": sample_id,
# #                     "source_video": str(video_path),
# #                     "audio_path": str(wav_path),
# #                     "reason": "could_not_read_wav",
# #                     "error": str(ex),
# #                     "metadata": row,
# #                 }
# #                 f_skip.write(json.dumps(skip_record, ensure_ascii=False) + "\n")
# #                 print(f"Could not read wav {wav_path}: {ex}")
# #                 continue

# #             if y_original.ndim > 1:
# #                 y_original = y_original.mean(axis=1)

# #             duration = len(y_original) / sr

# #             if duration <= 0:
# #                 skipped_count += 1
# #                 skip_record = {
# #                     "index": idx,
# #                     "id": sample_id,
# #                     "source_video": str(video_path),
# #                     "audio_path": str(wav_path),
# #                     "reason": "empty_audio",
# #                     "metadata": row,
# #                 }
# #                 f_skip.write(json.dumps(skip_record, ensure_ascii=False) + "\n")
# #                 print(f"Empty audio: {wav_path}")
# #                 continue

# #             speech_region = get_speech_region_silero(
# #                 wav_path=wav_path,
# #                 model=vad_model,
# #                 get_speech_timestamps=get_speech_timestamps,
# #                 read_audio=read_audio,
# #                 sr=sr,
# #                 threshold=vad_threshold,
# #                 min_speech_duration_ms=min_speech_duration_ms,
# #                 min_silence_duration_ms=min_silence_duration_ms,
# #                 speech_pad_ms=speech_pad_ms,
# #             )

# #             if speech_region is None:
# #                 skipped_count += 1
# #                 skip_record = {
# #                     "index": idx,
# #                     "id": sample_id,
# #                     "source_video": str(video_path),
# #                     "audio_path": str(wav_path),
# #                     "duration": round(duration, 3),
# #                     "reason": "no_speech_detected",
# #                     "metadata": row,
# #                 }
# #                 f_skip.write(json.dumps(skip_record, ensure_ascii=False) + "\n")
# #                 print(f"No speech detected, skipping: {sample_id}")
# #                 continue

# #             (
# #                 y_speech,
# #                 original_speech_start,
# #                 original_speech_end,
# #                 speech_timestamps_sec,
# #             ) = speech_region

# #             keep, filter_reason, speech_stats = should_keep_audio(
# #                 duration=duration,
# #                 y_original=y_original,
# #                 y_speech=y_speech,
# #                 speech_timestamps_sec=speech_timestamps_sec,
# #                 min_clip_duration_sec=min_clip_duration_sec,
# #                 min_total_speech_sec=min_total_speech_sec,
# #                 min_longest_segment_sec=min_longest_segment_sec,
# #                 min_speech_ratio=min_speech_ratio,
# #                 max_speech_ratio=max_speech_ratio,
# #                 min_speech_rms_db=min_speech_rms_db,
# #                 min_speech_peak_db=min_speech_peak_db,
# #             )

# #             if enable_speech_filtering and not keep:
# #                 skipped_count += 1
# #                 skip_record = {
# #                     "index": idx,
# #                     "id": sample_id,
# #                     "source_video": str(video_path),
# #                     "audio_path": str(wav_path),
# #                     "duration": round(duration, 3),
# #                     "reason": filter_reason,
# #                     "speech_stats": speech_stats,
# #                     "speech_timestamps_original": speech_timestamps_sec,
# #                     "metadata": row,
# #                 }
# #                 f_skip.write(json.dumps(skip_record, ensure_ascii=False) + "\n")
# #                 print(f"Skipping {sample_id}: {filter_reason} | {speech_stats}")
# #                 continue

# #             sf.write(trimmed_wav_path, y_speech, sr)

# #             if use_flamingo:
# #                 try:
# #                     speech_trimmed_flamingo, tone_trimmed_flamingo, flamingo_raw_trimmed = generate_flamingo_speech_and_tone(
# #                         audio_path=trimmed_wav_path,
# #                         model=flamingo_model,
# #                         processor=flamingo_processor,
# #                     )
# #                 except Exception as ex:
# #                     print(f"Flamingo trimmed failed for {sample_id}: {ex}")
# #                     speech_trimmed_flamingo = "unclear speech"
# #                     tone_trimmed_flamingo = "unclear vocal tone"
# #                     flamingo_raw_trimmed = ""

# #                 try:
# #                     speech_original_flamingo, tone_original_flamingo_cleaned, flamingo_raw_original = generate_flamingo_speech_and_tone(
# #                         audio_path=wav_path,
# #                         model=flamingo_model,
# #                         processor=flamingo_processor,
# #                     )
# #                 except Exception as ex:
# #                     print(f"Flamingo original failed for {sample_id}: {ex}")
# #                     speech_original_flamingo = "unclear speech"
# #                     tone_original_flamingo_cleaned = "unclear vocal tone"
# #                     flamingo_raw_original = ""

# #                 if use_tone_extractor_llm and flamingo_raw_original.strip():
# #                     try:
# #                         speech_original_llm_extracted, tone_original_llm_extracted, llm_raw_extraction = extract_speech_and_tone_with_llm(
# #                             text=flamingo_raw_original,
# #                             model_llm=model_llm,
# #                             tokenizer=tokenizer_llm,
# #                         )
# #                     except Exception as ex:
# #                         print(f"Speech/tone extractor LLM failed for {sample_id}: {ex}")
# #                         speech_original_llm_extracted = speech_original_flamingo
# #                         tone_original_llm_extracted = tone_original_flamingo_cleaned
# #                         llm_raw_extraction = ""
# #                 else:
# #                     speech_original_llm_extracted = speech_original_flamingo
# #                     tone_original_llm_extracted = tone_original_flamingo_cleaned
# #                     llm_raw_extraction = ""

# #                 final_speech = speech_original_llm_extracted
# #                 final_tone = tone_original_llm_extracted

# #             else:
# #                 speech_trimmed_flamingo = "not generated"
# #                 tone_trimmed_flamingo = "not generated"
# #                 flamingo_raw_trimmed = ""

# #                 speech_original_flamingo = "not generated"
# #                 tone_original_flamingo_cleaned = "not generated"
# #                 flamingo_raw_original = ""

# #                 speech_original_llm_extracted = "not generated"
# #                 tone_original_llm_extracted = "not generated"
# #                 llm_raw_extraction = ""

# #                 final_speech = "not generated"
# #                 final_tone = "not generated"

# #             event = {
# #                 "type": "speech_emotion",
# #                 "dataset": dataset_name,
# #                 "split": split,

# #                 "id": sample_id,
# #                 "index": idx,
# #                 "source_video": str(video_path),

# #                 "speaker": "speaker1",

# #                 "utterance": utterance,
# #                 "speech": final_speech,
# #                 "tone": final_tone,
# #                 "emotion": emotion,

# #                 "speech_trimmed_flamingo": speech_trimmed_flamingo,
# #                 "tone_trimmed_flamingo": tone_trimmed_flamingo,
# #                 "flamingo_raw_trimmed": flamingo_raw_trimmed,

# #                 "speech_original_flamingo": speech_original_flamingo,
# #                 "tone_original_flamingo_cleaned": tone_original_flamingo_cleaned,
# #                 "flamingo_raw_original": flamingo_raw_original,

# #                 "speech_original_llm_extracted": speech_original_llm_extracted,
# #                 "tone_original_llm_extracted": tone_original_llm_extracted,
# #                 "llm_raw_extraction": llm_raw_extraction,

# #                 "start": 0.0,
# #                 "end": round(duration, 3),

# #                 "original_speech_start": round(original_speech_start, 3),
# #                 "original_speech_end": round(original_speech_end, 3),
# #                 "speech_timestamps_original": speech_timestamps_sec,

# #                 "speech_stats": speech_stats,
# #                 "filter_reason": filter_reason,

# #                 "audio_path": str(wav_path),
# #                 "trimmed_wav": str(trimmed_wav_path),

# #                 "metadata": row,
# #             }

# #             event["text"] = build_target_text(event)
# #             record = {
# #                 "id": sample_id,
# #                 "dataset": dataset_name,
# #                 "split": split,
# #                 "source_video": str(video_path),
# #                 "audio_path": str(wav_path),
# #                 "trimmed_wav": str(trimmed_wav_path),
# #                 "events": [event],
# #                 "target_text": event["text"],
# #                 "instruction": (
# #                     "Describe the timestamped speech, vocal tone, "
# #                     "and affective event in the audio."
# #                 ),
# #             }

# #             f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
# #             kept_count += 1

# #             if idx % 25 == 0:
# #                 print(
# #                     f"Processed {idx + 1}/{n} | "
# #                     f"kept={kept_count} | skipped={skipped_count} | id={sample_id}"
# #                 )

# #     print("=" * 80)
# #     print(f"Saved JSONL: {output_jsonl}")
# #     print(f"Saved skipped log: {skipped_jsonl}")
# #     print(f"Saved audio to: {output_audio_dir}")
# #     print(f"Saved trimmed audio to: {output_trimmed_dir}")
# #     print(f"Kept: {kept_count}")
# #     print(f"Skipped: {skipped_count}")
# #     print("=" * 80)


# # if __name__ == "__main__":

# #     build_video_emotion_audio_timeline(
# #         dataset_name="DEFW",
# #         annotation_csv=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/DFEW/train_set_1.csv"),
# #         video_root=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/DFEW"),
# #         output_root=Path("./defw_audio_timeline"),
# #         split="train",

# #         video_column_candidates=("video",),
# #         emotion_column_candidates=("emotion",),

# #         sr=16000,
# #         max_samples=None,

# #         vad_threshold=0.35,
# #         min_speech_duration_ms=300,
# #         min_silence_duration_ms=500,
# #         speech_pad_ms=100,

# #         enable_speech_filtering=True,
# #         min_clip_duration_sec=0.7,
# #         min_total_speech_sec=0.8,
# #         min_longest_segment_sec=0.5,
# #         min_speech_ratio=0.08,

# #         min_speech_rms_db=-45.0,
# #         min_speech_peak_db=-35.0,

# #         use_flamingo=True,
# #         flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

# #         use_tone_extractor_llm=True,
# #         tone_extractor_model_id="Qwen/Qwen2.5-14B-Instruct",

# #         overwrite_audio=False,
# #     )


# from pathlib import Path
# import json
# import re
# import subprocess
# import math
# import tempfile

# import numpy as np
# import pandas as pd
# import soundfile as sf
# import torch
# import parselmouth

# from transformers import AutoTokenizer, AutoModelForCausalLM


# # ============================================================
# # Generic helpers
# # ============================================================

# def make_safe_id(x: str) -> str:
#     x = str(x)
#     x = Path(x).stem
#     x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
#     return x


# def safe_get(row, possible_keys, default=None):
#     for key in possible_keys:
#         if key in row and pd.notna(row[key]):
#             return row[key]
#     return default


# def safe_float(x, default=0.0):
#     try:
#         if x is None:
#             return default
#         x = float(x)
#         if math.isnan(x) or math.isinf(x):
#             return default
#         return x
#     except Exception:
#         return default


# def normalize_text(text: str) -> str:
#     text = str(text).lower()
#     text = re.sub(r"[^a-z0-9\s']", " ", text)
#     text = re.sub(r"\s+", " ", text).strip()
#     return text


# def tokenize_text(text: str):
#     text = normalize_text(text)
#     return [] if not text else text.split()


# def find_video_path(video_root: Path, video_name: str):
#     video_name = str(video_name)

#     candidates = [
#         video_root / video_name,
#         video_root / f"{video_name}.mp4",
#         video_root / f"{video_name}.avi",
#         video_root / f"{video_name}.mov",
#         video_root / f"{video_name}.mkv",
#         video_root / f"{video_name}.webm",
#     ]

#     for path in candidates:
#         if path.exists():
#             return path

#     stem = Path(video_name).stem
#     video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

#     for m in video_root.rglob(f"{stem}.*"):
#         if m.suffix.lower() in video_exts:
#             return m

#     return None


# def extract_audio(video_path: Path, wav_path: Path, sr: int = 16000, overwrite: bool = False):
#     wav_path.parent.mkdir(parents=True, exist_ok=True)

#     if wav_path.exists() and not overwrite:
#         return True

#     cmd = [
#         "ffmpeg", "-y",
#         "-i", str(video_path),
#         "-vn",
#         "-ac", "1",
#         "-ar", str(sr),
#         str(wav_path),
#     ]

#     try:
#         subprocess.run(
#             cmd,
#             check=True,
#             stdout=subprocess.DEVNULL,
#             stderr=subprocess.DEVNULL,
#         )
#         return wav_path.exists()
#     except subprocess.CalledProcessError:
#         return False


# def load_wav_mono(wav_path: Path):
#     y, sr = sf.read(wav_path, dtype="float32")
#     if y.ndim > 1:
#         y = y.mean(axis=1)
#     return y, sr


# def write_wav(wav_path: Path, y: np.ndarray, sr: int):
#     wav_path.parent.mkdir(parents=True, exist_ok=True)
#     sf.write(wav_path, y.astype(np.float32), sr)


# def rms_db(y: np.ndarray, eps: float = 1e-8) -> float:
#     if y is None or len(y) == 0:
#         return -100.0
#     rms = np.sqrt(np.mean(y ** 2))
#     return float(20 * np.log10(rms + eps))


# def peak_db(y: np.ndarray, eps: float = 1e-8) -> float:
#     if y is None or len(y) == 0:
#         return -100.0
#     peak = np.max(np.abs(y))
#     return float(20 * np.log10(peak + eps))


# def interval_duration(intervals):
#     return round(sum(max(0.0, x["end"] - x["start"]) for x in intervals), 3)


# def merge_intervals(intervals, gap_sec=0.10):
#     if len(intervals) == 0:
#         return []

#     intervals = sorted(intervals, key=lambda x: x["start"])
#     merged = [dict(intervals[0])]

#     for seg in intervals[1:]:
#         prev = merged[-1]
#         if seg["start"] - prev["end"] <= gap_sec:
#             prev["end"] = max(prev["end"], seg["end"])
#             prev.setdefault("merged_from", []).append({
#                 "start": seg["start"],
#                 "end": seg["end"],
#             })
#         else:
#             merged.append(dict(seg))

#     return merged


# def json_dumps(x):
#     return json.dumps(x, ensure_ascii=False)


# # ============================================================
# # Audio statistics and filtering
# # ============================================================

# def summarize_speech_segments(speech_timestamps_sec, duration: float):
#     segment_durations = [
#         max(0.0, seg["end"] - seg["start"])
#         for seg in speech_timestamps_sec
#     ]

#     total_speech_duration = float(sum(segment_durations))
#     longest_speech_segment = float(max(segment_durations)) if segment_durations else 0.0
#     speech_ratio = float(total_speech_duration / duration) if duration > 0 else 0.0

#     gaps = []
#     if speech_timestamps_sec:
#         sorted_segs = sorted(speech_timestamps_sec, key=lambda x: x["start"])
#         prev_end = 0.0
#         for seg in sorted_segs:
#             if seg["start"] > prev_end:
#                 gaps.append(seg["start"] - prev_end)
#             prev_end = max(prev_end, seg["end"])
#         if duration > prev_end:
#             gaps.append(duration - prev_end)

#     return {
#         "num_speech_segments": len(segment_durations),
#         "total_speech_duration": round(total_speech_duration, 3),
#         "longest_speech_segment": round(longest_speech_segment, 3),
#         "speech_ratio": round(speech_ratio, 4),
#         "max_non_speech_gap": round(max(gaps), 3) if gaps else 0.0,
#     }


# def should_keep_audio(
#     duration: float,
#     y_original: np.ndarray,
#     y_speech_concat: np.ndarray,
#     speech_timestamps_sec,
#     min_clip_duration_sec: float = 0.7,
#     min_total_speech_sec: float = 0.6,
#     min_longest_segment_sec: float = 0.35,
#     min_speech_ratio: float = 0.05,
#     max_speech_ratio: float | None = None,
#     min_speech_rms_db: float = -48.0,
#     min_speech_peak_db: float = -38.0,
# ):
#     speech_stats = summarize_speech_segments(speech_timestamps_sec, duration)

#     energy_stats = {
#         "original_rms_db": round(rms_db(y_original), 2),
#         "speech_rms_db": round(rms_db(y_speech_concat), 2),
#         "speech_peak_db": round(peak_db(y_speech_concat), 2),
#     }

#     stats = {
#         **speech_stats,
#         **energy_stats,
#         "duration": round(duration, 3),
#     }

#     if duration < min_clip_duration_sec:
#         return False, "clip_too_short", stats

#     if speech_stats["total_speech_duration"] < min_total_speech_sec:
#         return False, "too_little_total_speech", stats

#     if speech_stats["longest_speech_segment"] < min_longest_segment_sec:
#         return False, "speech_too_fragmented", stats

#     if speech_stats["speech_ratio"] < min_speech_ratio:
#         return False, "speech_ratio_too_low", stats

#     if max_speech_ratio is not None and speech_stats["speech_ratio"] > max_speech_ratio:
#         return False, "speech_ratio_too_high", stats

#     if energy_stats["speech_rms_db"] < min_speech_rms_db:
#         return False, "speech_too_quiet_rms", stats

#     if energy_stats["speech_peak_db"] < min_speech_peak_db:
#         return False, "speech_too_quiet_peak", stats

#     return True, "keep", stats


# # ============================================================
# # Silero VAD
# # ============================================================

# def load_silero_vad():
#     model, utils = torch.hub.load(
#         repo_or_dir="snakers4/silero-vad",
#         model="silero_vad",
#         trust_repo=True,
#     )

#     (
#         get_speech_timestamps,
#         save_audio,
#         read_audio,
#         VADIterator,
#         collect_chunks,
#     ) = utils

#     return model, get_speech_timestamps, read_audio


# def get_speech_timestamps_silero(
#     wav_path: Path,
#     model,
#     get_speech_timestamps,
#     read_audio,
#     sr: int = 16000,
#     threshold: float = 0.30,
#     min_speech_duration_ms: int = 150,
#     min_silence_duration_ms: int = 300,
#     speech_pad_ms: int = 80,
# ):
#     wav = read_audio(str(wav_path), sampling_rate=sr)

#     speech_timestamps = get_speech_timestamps(
#         wav,
#         model,
#         sampling_rate=sr,
#         threshold=threshold,
#         min_speech_duration_ms=min_speech_duration_ms,
#         min_silence_duration_ms=min_silence_duration_ms,
#         speech_pad_ms=speech_pad_ms,
#     )

#     return [
#         {
#             "start": round(seg["start"] / sr, 3),
#             "end": round(seg["end"] / sr, 3),
#         }
#         for seg in speech_timestamps
#     ]


# def build_speech_concat_array(y_full: np.ndarray, sr: int, speech_timestamps_sec):
#     chunks = []

#     for seg in speech_timestamps_sec:
#         s = max(0, int(round(seg["start"] * sr)))
#         e = min(len(y_full), int(round(seg["end"] * sr)))
#         if e > s:
#             chunks.append(y_full[s:e].astype(np.float32))

#     if not chunks:
#         return np.zeros(0, dtype=np.float32)

#     return np.concatenate(chunks, axis=0)


# def build_continuous_speech_crop(
#     y_full: np.ndarray,
#     sr: int,
#     speech_timestamps_sec,
#     out_wav_path: Path,
#     left_pad_sec: float = 0.05,
#     right_pad_sec: float = 0.08,
# ):
#     if len(speech_timestamps_sec) == 0:
#         return None

#     speech_timestamps_sec = sorted(speech_timestamps_sec, key=lambda x: x["start"])

#     audio_duration = len(y_full) / sr
#     crop_start = max(0.0, speech_timestamps_sec[0]["start"] - left_pad_sec)
#     crop_end = min(audio_duration, speech_timestamps_sec[-1]["end"] + right_pad_sec)

#     if crop_end <= crop_start:
#         return None

#     s = max(0, int(round(crop_start * sr)))
#     e = min(len(y_full), int(round(crop_end * sr)))
#     if e <= s:
#         return None

#     y_crop = y_full[s:e].astype(np.float32)
#     write_wav(out_wav_path, y_crop, sr)

#     speech_timestamps_crop = []
#     for seg in speech_timestamps_sec:
#         inter_start = max(seg["start"], crop_start)
#         inter_end = min(seg["end"], crop_end)
#         if inter_end <= inter_start:
#             continue

#         speech_timestamps_crop.append({
#             "start": round(inter_start - crop_start, 3),
#             "end": round(inter_end - crop_start, 3),
#             "source_start": round(inter_start, 3),
#             "source_end": round(inter_end, 3),
#         })

#     return {
#         "audio_path": str(out_wav_path),
#         "duration": round(len(y_crop) / sr, 3),
#         "crop_start_original_audio": round(crop_start, 3),
#         "crop_end_original_audio": round(crop_end, 3),
#         "speech_timestamps_crop": speech_timestamps_crop,
#     }


# def build_speech_only_rebuild(
#     y_full: np.ndarray,
#     sr: int,
#     speech_timestamps_sec,
#     out_wav_path: Path,
#     merge_gap_sec: float = 0.10,
#     silence_between_segments_sec: float = 0.08,
# ):
#     if len(speech_timestamps_sec) == 0:
#         return None

#     intervals = merge_intervals(speech_timestamps_sec, gap_sec=merge_gap_sec)
#     silence = np.zeros(int(round(silence_between_segments_sec * sr)), dtype=np.float32)

#     chunks = []
#     final_timestamps = []
#     cursor = 0.0

#     for seg in intervals:
#         s = max(0, int(round(seg["start"] * sr)))
#         e = min(len(y_full), int(round(seg["end"] * sr)))
#         if e <= s:
#             continue

#         chunk = y_full[s:e].astype(np.float32)
#         chunk_dur = len(chunk) / sr

#         if chunks and len(silence) > 0:
#             chunks.append(silence)
#             cursor += len(silence) / sr

#         start_final = cursor
#         end_final = cursor + chunk_dur

#         final_timestamps.append({
#             "start": round(start_final, 3),
#             "end": round(end_final, 3),
#             "source_start": round(seg["start"], 3),
#             "source_end": round(seg["end"], 3),
#         })

#         chunks.append(chunk)
#         cursor = end_final

#     if not chunks:
#         return None

#     y_final = np.concatenate(chunks, axis=0)
#     write_wav(out_wav_path, y_final, sr)

#     return {
#         "audio_path": str(out_wav_path),
#         "duration": round(len(y_final) / sr, 3),
#         "speech_timestamps_rebuilt": final_timestamps,
#         "source_intervals": intervals,
#     }


# # ============================================================
# # Whisper ASR
# # ============================================================

# def load_whisper_asr(model_name: str = "large-v3", device: str | None = None):
#     import whisper

#     if device is None:
#         device = "cuda" if torch.cuda.is_available() else "cpu"

#     return whisper.load_model(model_name, device=device)


# def transcribe_audio_whisper(
#     wav_path: Path,
#     whisper_model,
#     language: str | None = None,
# ):
#     """
#     Transcribe with Whisper.

#     If language=None, Whisper auto-detects the spoken language.
#     This is important for DFEW/MAFW because the speech is not always English.
#     """
#     if whisper_model is None:
#         return "", {}

#     try:
#         kwargs = {
#             "fp16": torch.cuda.is_available(),
#             "verbose": False,
#             "task": "transcribe",
#         }

#         if language is not None:
#             kwargs["language"] = language

#         result = whisper_model.transcribe(
#             str(wav_path),
#             **kwargs,
#         )

#         text = result.get("text", "")
#         return text.strip(), result

#     except Exception as ex:
#         print(f"[WARN] Whisper failed on {wav_path}: {ex}")
#         return "", {}


# # ============================================================
# # Parselmouth acoustic features
# # ============================================================

# def summarize_level(value, low_thr, high_thr, low_text, mid_text, high_text):
#     if value < low_thr:
#         return low_text
#     if value > high_thr:
#         return high_text
#     return mid_text


# def extract_parselmouth_features(
#     wav_path: Path,
#     pitch_floor: float = 75.0,
#     pitch_ceiling: float = 500.0,
# ):
#     snd = parselmouth.Sound(str(wav_path))
#     duration = safe_float(snd.get_total_duration(), 0.0)

#     pitch = snd.to_pitch(
#         pitch_floor=pitch_floor,
#         pitch_ceiling=pitch_ceiling,
#     )
#     pitch_values = pitch.selected_array["frequency"]
#     pitch_values = pitch_values[pitch_values > 0]

#     if len(pitch_values) > 0:
#         pitch_mean = safe_float(np.mean(pitch_values), 0.0)
#         pitch_std = safe_float(np.std(pitch_values), 0.0)
#         pitch_min = safe_float(np.min(pitch_values), 0.0)
#         pitch_max = safe_float(np.max(pitch_values), 0.0)
#         pitch_range = pitch_max - pitch_min
#         voiced_ratio = len(pitch_values) / max(1, len(pitch.selected_array["frequency"]))
#     else:
#         pitch_mean = pitch_std = pitch_min = pitch_max = pitch_range = 0.0
#         voiced_ratio = 0.0

#     intensity_obj = snd.to_intensity()
#     intensity_values = intensity_obj.values[0]
#     intensity_values = intensity_values[np.isfinite(intensity_values)]

#     if len(intensity_values) > 0:
#         intensity_mean = safe_float(np.mean(intensity_values), 0.0)
#         intensity_std = safe_float(np.std(intensity_values), 0.0)
#         intensity_min = safe_float(np.min(intensity_values), 0.0)
#         intensity_max = safe_float(np.max(intensity_values), 0.0)
#         intensity_range = intensity_max - intensity_min
#     else:
#         intensity_mean = intensity_std = intensity_min = intensity_max = intensity_range = 0.0

#     try:
#         point_process = parselmouth.praat.call(
#             snd, "To PointProcess (periodic, cc)", pitch_floor, pitch_ceiling
#         )
#         jitter_local = safe_float(
#             parselmouth.praat.call(
#                 point_process,
#                 "Get jitter (local)",
#                 0, 0, pitch_floor, pitch_ceiling, 1.3
#             ),
#             0.0,
#         )
#         shimmer_local = safe_float(
#             parselmouth.praat.call(
#                 [snd, point_process],
#                 "Get shimmer (local)",
#                 0, 0, pitch_floor, pitch_ceiling, 1.3, 1.6
#             ),
#             0.0,
#         )
#     except Exception:
#         jitter_local = 0.0
#         shimmer_local = 0.0

#     try:
#         harmonicity = snd.to_harmonicity_cc()
#         hnr_mean = safe_float(parselmouth.praat.call(harmonicity, "Get mean", 0, 0), 0.0)
#     except Exception:
#         hnr_mean = 0.0

#     features = {
#         "duration_sec": round(duration, 3),

#         "pitch_mean_hz": round(pitch_mean, 3),
#         "pitch_std_hz": round(pitch_std, 3),
#         "pitch_min_hz": round(pitch_min, 3),
#         "pitch_max_hz": round(pitch_max, 3),
#         "pitch_range_hz": round(pitch_range, 3),
#         "voiced_ratio": round(voiced_ratio, 4),

#         "intensity_mean_db": round(intensity_mean, 3),
#         "intensity_std_db": round(intensity_std, 3),
#         "intensity_min_db": round(intensity_min, 3),
#         "intensity_max_db": round(intensity_max, 3),
#         "intensity_range_db": round(intensity_range, 3),

#         "jitter_local": round(jitter_local, 6),
#         "shimmer_local": round(shimmer_local, 6),
#         "hnr_mean_db": round(hnr_mean, 3),
#     }

#     summary_parts = []

#     if pitch_mean > 0:
#         summary_parts.append(
#             f"average pitch {pitch_mean:.1f} Hz, pitch variation {pitch_std:.1f} Hz, range {pitch_range:.1f} Hz"
#         )
#         summary_parts.append(
#             summarize_level(
#                 pitch_range,
#                 40.0,
#                 120.0,
#                 "relatively narrow pitch range",
#                 "moderate pitch variation",
#                 "wide pitch variation",
#             )
#         )
#     else:
#         summary_parts.append("pitch could not be reliably estimated")

#     if intensity_mean > 0:
#         summary_parts.append(
#             f"average intensity {intensity_mean:.1f} dB, intensity variation {intensity_std:.1f} dB"
#         )
#         summary_parts.append(
#             summarize_level(
#                 intensity_range,
#                 8.0,
#                 20.0,
#                 "fairly steady loudness",
#                 "moderate loudness variation",
#                 "strong loudness variation",
#             )
#         )
#     else:
#         summary_parts.append("intensity could not be reliably estimated")

#     summary_parts.append(
#         summarize_level(
#             jitter_local,
#             0.01,
#             0.03,
#             "stable phonation",
#             "some irregular pitch perturbation",
#             "high pitch perturbation",
#         )
#     )

#     summary_parts.append(
#         summarize_level(
#             shimmer_local,
#             0.03,
#             0.08,
#             "stable amplitude",
#             "some amplitude instability",
#             "high amplitude instability",
#         )
#     )

#     summary_parts.append(
#         summarize_level(
#             hnr_mean,
#             10.0,
#             20.0,
#             "rather noisy or breathy voice quality",
#             "moderately clear voice quality",
#             "clear harmonic voice quality",
#         )
#     )

#     acoustic_summary = "; ".join(summary_parts)
#     return features, acoustic_summary


# # ============================================================
# # Flamingo speech and tone extraction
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


# def clean_model_output(text: str) -> str:
#     text = str(text).strip()

#     text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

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


# def strip_timestamps(text: str) -> str:
#     text = re.sub(
#         r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
#         "",
#         text,
#         flags=re.IGNORECASE,
#     )
#     text = re.sub(r"<\|[\d.]+\|>s?", "", text)
#     return text.strip(" .,\n\t")


# def extract_speech_and_tone(text: str):
#     text = clean_model_output(text)

#     speech = ""
#     tone = ""

#     speech_match = re.search(
#         r"\[speech\]\s*:?\s*(.*?)(?=\[tone\]\s*:?|$)",
#         text,
#         flags=re.IGNORECASE | re.DOTALL,
#     )

#     tone_match = re.search(
#         r"\[tone\]\s*:?\s*(.*)",
#         text,
#         flags=re.IGNORECASE | re.DOTALL,
#     )

#     if speech_match:
#         speech = speech_match.group(1).strip(" .,\n\t")

#     if tone_match:
#         tone = tone_match.group(1).strip(" .,\n\t")

#     speech = strip_timestamps(speech)
#     tone = strip_timestamps(tone)

#     if not speech:
#         speech = "unclear speech"

#     if not tone:
#         tone = "unclear vocal tone"

#     return speech, tone


# @torch.inference_mode()
# def generate_flamingo_speech_and_tone(
#     audio_path: Path,
#     model,
#     processor,
#     max_new_tokens: int = 1024,
# ):
#     prompt = (
#         "Reason step by step with timestamps before answering. "
#         "Listen to the main foreground speaker's speech, extract the speech transcript, vocal tone and delivery. "
#         "If there are multiple speakers or overlapping voices, say so in the tone or speech field. "
#         "Do not infer the emotion label. "
#         "For [Tone], mention pitch, loudness, speaking rate, pauses, tension, laughter, "
#         "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
#         "If speech is not clear, say [Speech]: unclear speech. "
#         "If there is no clear tone, say [Tone]: unclear vocal tone. "
#         "Final answer after thinking must be exactly in this format: "
#         "[Speech]: transcript, [Tone]: description."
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

#     speech, tone = extract_speech_and_tone(output)
#     return speech, tone, output


# # ============================================================
# # Qwen LLM extraction and validation
# # ============================================================

# def load_text_llm(
#     model_id: str = "Qwen/Qwen2.5-14B-Instruct",
#     dtype=torch.bfloat16,
# ):
#     tokenizer = AutoTokenizer.from_pretrained(model_id)

#     model_llm = AutoModelForCausalLM.from_pretrained(
#         model_id,
#         torch_dtype=dtype,
#         device_map="cuda" if torch.cuda.is_available() else "auto",
#     ).eval()

#     return model_llm, tokenizer


# @torch.inference_mode()
# def extract_speech_and_tone_with_llm(
#     text: str,
#     acoustic_summary: str,
#     acoustic_features: dict,
#     whisper_asr_text: str,
#     model_llm,
#     tokenizer,
#     max_new_tokens: int = 160,
# ):
#     prompt = f"""
# You are a careful speech and vocal-tone extractor.

# Inputs:
# 1. Raw audio-model output
# 2. Whisper ASR transcript
# 3. Low-level acoustic features

# Rules:
# - Focus on the main foreground speaker only.
# - Do not infer emotion labels.
# - Stay faithful to the evidence.
# - If speech is unclear, output [Speech]: unclear speech.
# - If there are multiple speakers or overlapping speech, mention that briefly in [Tone].
# - Use the acoustic features only to support vocal delivery, not to invent content.
# - Output exactly:
# [Speech]: transcript, [Tone]: description.

# Raw audio-model output:
# {text}

# Whisper ASR transcript:
# {whisper_asr_text}

# Note:
# The speech may be non-English. Preserve the original language in [Speech] unless the model output already provides a faithful English translation.

# Acoustic summary:
# {acoustic_summary}

# Acoustic features:
# {json.dumps(acoustic_features, ensure_ascii=False)}

# Output:
# """

#     messages = [{"role": "user", "content": prompt}]

#     formatted_prompt = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True,
#     )

#     inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model_llm.device)

#     output = model_llm.generate(
#         **inputs,
#         max_new_tokens=max_new_tokens,
#         do_sample=False,
#     )

#     completion = output[:, inputs["input_ids"].shape[1]:]
#     decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

#     speech, tone = extract_speech_and_tone(decoded)
#     return speech, tone, decoded


# def extract_json_object(text: str):
#     text = str(text).strip()
#     text = re.sub(r"```json\s*", "", text, flags=re.IGNORECASE)
#     text = re.sub(r"```\s*", "", text)

#     m = re.search(r"\{.*\}", text, flags=re.DOTALL)
#     if not m:
#         return None

#     try:
#         return json.loads(m.group(0))
#     except Exception:
#         return None


# @torch.inference_mode()
# def validate_sample_with_llm(
#     dataset_name: str,
#     emotion: str,
#     whisper_asr_text: str,
#     flamingo_speech: str,
#     flamingo_tone: str,
#     flamingo_raw: str,
#     final_speech: str,
#     final_tone: str,
#     speech_stats: dict,
#     acoustic_summary: str,
#     acoustic_features: dict,
#     model_llm,
#     tokenizer,
#     max_new_tokens: int = 256,
# ):
#     prompt = f"""
# You are validating an automatically processed audio sample from an emotion dataset.

# The dataset has an emotion label, but no gold transcript.
# Your job is not to force the speech/tone to match the emotion label.
# Your job is to decide whether the sample is usable for training a model to output speech, vocal tone, and emotion.

# Decide:
# - speech_quality: clear | partial | unclear
# - speaker_status: single_speaker | multiple_speakers | uncertain
# - tone_status: supported | weak | unsupported
# - keep_status: keep | flag | skip
# - reason: short explanation

# Guidelines:
# - keep: clear or reasonably partial speech, one main speaker, tone supported.
# - flag: usable but imperfect, such as partial speech, some background noise, weak tone.
# - skip: mostly unclear speech, strong multiple-speaker overlap, no speech, music/noise/laughter only, or unsupported hallucinated transcript.
# - Do not reject just because the vocal tone does not obviously match the emotion label.

# Dataset: {dataset_name}
# Emotion label: {emotion}

# Whisper ASR transcript:
# {whisper_asr_text}

# Note:
# The transcript may be non-English. Do not mark it invalid only because it is not English.

# Final extracted speech:
# {final_speech}

# Final extracted tone:
# {final_tone}

# Flamingo extracted speech:
# {flamingo_speech}

# Flamingo extracted tone:
# {flamingo_tone}

# Flamingo raw:
# {flamingo_raw}

# VAD and energy stats:
# {json.dumps(speech_stats, ensure_ascii=False)}

# Acoustic summary:
# {acoustic_summary}

# Acoustic features:
# {json.dumps(acoustic_features, ensure_ascii=False)}

# Output only valid JSON with this schema:
# {{
#   "speech_quality": "clear|partial|unclear",
#   "speaker_status": "single_speaker|multiple_speakers|uncertain",
#   "tone_status": "supported|weak|unsupported",
#   "keep_status": "keep|flag|skip",
#   "reason": "short reason"
# }}
# """

#     messages = [{"role": "user", "content": prompt}]

#     formatted_prompt = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True,
#     )

#     inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model_llm.device)

#     output = model_llm.generate(
#         **inputs,
#         max_new_tokens=max_new_tokens,
#         do_sample=False,
#     )

#     completion = output[:, inputs["input_ids"].shape[1]:]
#     decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

#     parsed = extract_json_object(decoded)
#     if parsed is None:
#         parsed = {
#             "speech_quality": "unclear",
#             "speaker_status": "uncertain",
#             "tone_status": "weak",
#             "keep_status": "flag",
#             "reason": "validator_json_parse_failed",
#             "raw_validator_output": decoded,
#         }

#     return parsed, decoded


# def heuristic_validate_sample(
#     whisper_asr_text: str,
#     final_speech: str,
#     final_tone: str,
#     speech_stats: dict,
# ):
#     speech_tokens = tokenize_text(whisper_asr_text)
#     final_tokens = tokenize_text(final_speech)

#     suspicious_patterns = [
#         "multiple speaker",
#         "multiple speakers",
#         "overlapping",
#         "overlap",
#         "background voice",
#         "another voice",
#         "second speaker",
#         "two speakers",
#         "unclear speech",
#         "no clear speech",
#     ]

#     combined = f"{final_speech} {final_tone}".lower()

#     if speech_stats.get("total_speech_duration", 0.0) < 0.6:
#         return {
#             "speech_quality": "unclear",
#             "speaker_status": "uncertain",
#             "tone_status": "weak",
#             "keep_status": "skip",
#             "reason": "too_little_speech",
#         }

#     if any(p in combined for p in suspicious_patterns):
#         return {
#             "speech_quality": "partial",
#             "speaker_status": "multiple_speakers",
#             "tone_status": "weak",
#             "keep_status": "flag",
#             "reason": "possible_multiple_speakers_or_unclear_speech",
#         }

#     if len(speech_tokens) == 0 and len(final_tokens) <= 2:
#         return {
#             "speech_quality": "unclear",
#             "speaker_status": "uncertain",
#             "tone_status": "weak",
#             "keep_status": "flag",
#             "reason": "weak_or_missing_transcript",
#         }

#     return {
#         "speech_quality": "partial" if len(speech_tokens) <= 2 else "clear",
#         "speaker_status": "single_speaker",
#         "tone_status": "supported" if final_tone and final_tone != "unclear vocal tone" else "weak",
#         "keep_status": "keep",
#         "reason": "passed_heuristic_validation",
#     }


# # ============================================================
# # Annotation loading
# # ============================================================

# def load_annotations(annotation_path: Path):
#     if annotation_path.suffix.lower() == ".txt":
#         df = pd.read_csv(
#             annotation_path,
#             sep=r"\s+",
#             header=None,
#             names=["video", "emotion"],
#             engine="python",
#         )
#     else:
#         df = pd.read_csv(annotation_path)

#     return df


# # ============================================================
# # Target formatting
# # ============================================================

# def build_target_text(event):
#     tone = str(event.get("tone", "")).strip()
#     tone = re.sub(r"^\[tone\]\s*:?", "", tone, flags=re.IGNORECASE).strip()
#     if not tone:
#         tone = "unclear vocal tone"

#     speech_text = str(event.get("utterance", "")).strip()
#     if not speech_text:
#         speech_text = str(event.get("speech", "")).strip()
#     if not speech_text:
#         speech_text = "unclear speech"

#     text = f'[speech] <{event["speaker"]}>: "{speech_text}"'

#     text += (
#         f' from <|{event["start"]:.2f}|>s to <|{event["end"]:.2f}|>s, '
#         f'[tone] {tone}'
#     )

#     if event.get("emotion") is not None:
#         text += f', [emotion] {event["emotion"]}'

#     text += "."
#     return text



# # ============================================================
# # Memory cleanup
# # ============================================================

# def cleanup_torch_models(*objs):
#     """
#     Delete large model objects and clear CUDA cache before loading the next model.

#     Use this between:
#         1. Whisper + Flamingo pass
#         2. Qwen final pass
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


# # ============================================================
# # Pass 1: VAD + Whisper + Flamingo + acoustic features
# # ============================================================

# def build_dfew_mafw_intermediate_pass(
#     dataset_name: str,
#     annotation_csv: Path,
#     video_root: Path,
#     output_root: Path,
#     split: str = "train",
#     sr: int = 16000,

#     video_column_candidates=(
#         "video",
#         "video_name",
#         "file",
#         "file_name",
#         "path",
#         "clip",
#         "clip_name",
#     ),
#     id_column_candidates=(
#         "id",
#         "video_id",
#         "clip_id",
#         "name",
#         "video_name",
#     ),
#     text_column_candidates=(
#         "text",
#         "caption",
#         "description",
#         "utterance",
#         "transcript",
#         "english_description",
#         "description_en",
#     ),
#     emotion_column_candidates=(
#         "emotion",
#         "label",
#         "expression",
#         "category",
#         "single_label",
#         "compound_label",
#     ),

#     max_samples: int | None = None,

#     # VAD
#     vad_threshold: float = 0.30,
#     min_speech_duration_ms: int = 150,
#     min_silence_duration_ms: int = 300,
#     speech_pad_ms: int = 80,

#     # Cropping
#     continuous_left_pad_sec: float = 0.05,
#     continuous_right_pad_sec: float = 0.08,
#     build_speech_only_audit_audio: bool = True,
#     speech_only_merge_gap_sec: float = 0.10,
#     speech_only_silence_between_segments_sec: float = 0.08,

#     # Filtering
#     enable_speech_filtering: bool = True,
#     min_clip_duration_sec: float = 0.7,
#     min_total_speech_sec: float = 0.6,
#     min_longest_segment_sec: float = 0.35,
#     min_speech_ratio: float = 0.05,
#     max_speech_ratio: float | None = None,
#     min_speech_rms_db: float = -48.0,
#     min_speech_peak_db: float = -38.0,

#     # Whisper
#     use_whisper: bool = True,
#     whisper_model_name: str = "large-v3",

#     # Flamingo
#     use_flamingo: bool = True,
#     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

#     overwrite_audio: bool = False,
# ):
#     """
#     First pass:
#     - extracts audio
#     - runs VAD
#     - builds continuous crop as the main audio
#     - optionally builds speech-only audit audio
#     - runs Whisper
#     - extracts Parselmouth features
#     - runs Flamingo
#     - writes intermediate JSONL

#     No Qwen model is loaded in this pass.
#     """
#     output_root.mkdir(parents=True, exist_ok=True)

#     output_audio_dir = output_root / "audio"
#     output_continuous_dir = output_root / "continuous_speech_crop"
#     output_speech_only_dir = output_root / "speech_only_audit"

#     intermediate_jsonl = output_root / f"{dataset_name.lower()}_{split}_intermediate_no_qwen.jsonl"
#     pass1_skipped_jsonl = output_root / f"{dataset_name.lower()}_{split}_pass1_skipped.jsonl"

#     output_audio_dir.mkdir(parents=True, exist_ok=True)
#     output_continuous_dir.mkdir(parents=True, exist_ok=True)
#     output_speech_only_dir.mkdir(parents=True, exist_ok=True)

#     df = load_annotations(annotation_csv)

#     print("Columns:", list(df.columns))
#     print("Number of rows:", len(df))

#     print("Loading Silero VAD...")
#     vad_model, get_speech_timestamps, read_audio = load_silero_vad()

#     if use_whisper:
#         print("Loading Whisper...")
#         whisper_model = load_whisper_asr(model_name=whisper_model_name)
#     else:
#         whisper_model = None

#     if use_flamingo:
#         print("Loading Flamingo...")
#         flamingo_model, flamingo_processor = load_flamingo_next(
#             model_id=flamingo_model_id,
#         )
#     else:
#         flamingo_model, flamingo_processor = None, None

#     n = len(df) if max_samples is None else min(max_samples, len(df))

#     written_count = 0
#     skipped_count = 0

#     with (
#         intermediate_jsonl.open("w", encoding="utf-8") as f_out,
#         pass1_skipped_jsonl.open("w", encoding="utf-8") as f_skip,
#     ):
#         for idx in range(n):
#             row = df.iloc[idx].to_dict()

#             video_name = safe_get(row, video_column_candidates, default=None)
#             if video_name is None:
#                 video_name = safe_get(
#                     row,
#                     id_column_candidates,
#                     default=f"sample_{idx}",
#                 )

#             video_path = find_video_path(video_root, str(video_name))
#             if video_path is None:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": str(video_name),
#                     "reason": "missing_video",
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Missing video for row {idx}: {video_name}")
#                 continue

#             sample_id_raw = safe_get(
#                 row,
#                 id_column_candidates,
#                 default=Path(video_path).stem,
#             )
#             sample_id = make_safe_id(sample_id_raw)

#             utterance = safe_get(row, text_column_candidates, default="")
#             utterance = "" if utterance is None else str(utterance).strip()

#             emotion = safe_get(row, emotion_column_candidates, default=None)
#             if emotion is not None:
#                 emotion = str(emotion).strip()

#             wav_path = output_audio_dir / f"{sample_id}.wav"
#             continuous_wav_path = output_continuous_dir / f"{sample_id}_continuous.wav"
#             speech_only_wav_path = output_speech_only_dir / f"{sample_id}_speech_only.wav"

#             ok = extract_audio(
#                 video_path=video_path,
#                 wav_path=wav_path,
#                 sr=sr,
#                 overwrite=overwrite_audio,
#             )

#             if not ok:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "reason": "audio_extraction_failed",
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Audio extraction failed: {video_path}")
#                 continue

#             try:
#                 y_original, read_sr = load_wav_mono(wav_path)
#                 if read_sr != sr:
#                     raise ValueError(f"Expected {sr} Hz but found {read_sr}")
#             except Exception as ex:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "reason": "could_not_read_wav",
#                     "error": str(ex),
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Could not read wav {wav_path}: {ex}")
#                 continue

#             duration = len(y_original) / sr

#             if duration <= 0:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "reason": "empty_audio",
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Empty audio: {wav_path}")
#                 continue

#             speech_timestamps_original = get_speech_timestamps_silero(
#                 wav_path=wav_path,
#                 model=vad_model,
#                 get_speech_timestamps=get_speech_timestamps,
#                 read_audio=read_audio,
#                 sr=sr,
#                 threshold=vad_threshold,
#                 min_speech_duration_ms=min_speech_duration_ms,
#                 min_silence_duration_ms=min_silence_duration_ms,
#                 speech_pad_ms=speech_pad_ms,
#             )

#             if len(speech_timestamps_original) == 0:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "duration": round(duration, 3),
#                     "reason": "no_speech_detected",
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] No speech detected: {sample_id}")
#                 continue

#             y_speech_concat = build_speech_concat_array(
#                 y_full=y_original,
#                 sr=sr,
#                 speech_timestamps_sec=speech_timestamps_original,
#             )

#             keep, filter_reason, speech_stats = should_keep_audio(
#                 duration=duration,
#                 y_original=y_original,
#                 y_speech_concat=y_speech_concat,
#                 speech_timestamps_sec=speech_timestamps_original,
#                 min_clip_duration_sec=min_clip_duration_sec,
#                 min_total_speech_sec=min_total_speech_sec,
#                 min_longest_segment_sec=min_longest_segment_sec,
#                 min_speech_ratio=min_speech_ratio,
#                 max_speech_ratio=max_speech_ratio,
#                 min_speech_rms_db=min_speech_rms_db,
#                 min_speech_peak_db=min_speech_peak_db,
#             )

#             if enable_speech_filtering and not keep:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "duration": round(duration, 3),
#                     "reason": filter_reason,
#                     "speech_stats": speech_stats,
#                     "speech_timestamps_original": speech_timestamps_original,
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] {sample_id}: {filter_reason} | {speech_stats}")
#                 continue

#             continuous_build = build_continuous_speech_crop(
#                 y_full=y_original,
#                 sr=sr,
#                 speech_timestamps_sec=speech_timestamps_original,
#                 out_wav_path=continuous_wav_path,
#                 left_pad_sec=continuous_left_pad_sec,
#                 right_pad_sec=continuous_right_pad_sec,
#             )

#             if continuous_build is None:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "reason": "continuous_crop_failed",
#                     "speech_stats": speech_stats,
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Continuous crop failed: {sample_id}")
#                 continue

#             if build_speech_only_audit_audio:
#                 speech_only_build = build_speech_only_rebuild(
#                     y_full=y_original,
#                     sr=sr,
#                     speech_timestamps_sec=speech_timestamps_original,
#                     out_wav_path=speech_only_wav_path,
#                     merge_gap_sec=speech_only_merge_gap_sec,
#                     silence_between_segments_sec=speech_only_silence_between_segments_sec,
#                 )
#             else:
#                 speech_only_build = None

#             final_audio_path = Path(continuous_build["audio_path"])
#             final_audio_duration = continuous_build["duration"]

#             whisper_asr_text = ""
#             whisper_raw = {}
#             if use_whisper:
#                 whisper_asr_text, whisper_raw = transcribe_audio_whisper(
#                     wav_path=final_audio_path,
#                     whisper_model=whisper_model,
#                     language=None,
#                 )

#             try:
#                 acoustic_features, acoustic_summary = extract_parselmouth_features(final_audio_path)
#             except Exception as ex:
#                 print(f"[WARN] Parselmouth failed for {sample_id}: {ex}")
#                 acoustic_features = {}
#                 acoustic_summary = "acoustic features unavailable"

#             if use_flamingo:
#                 try:
#                     speech_flamingo, tone_flamingo, flamingo_raw = generate_flamingo_speech_and_tone(
#                         audio_path=final_audio_path,
#                         model=flamingo_model,
#                         processor=flamingo_processor,
#                     )
#                 except Exception as ex:
#                     print(f"[WARN] Flamingo failed for {sample_id}: {ex}")
#                     speech_flamingo = "unclear speech"
#                     tone_flamingo = "unclear vocal tone"
#                     flamingo_raw = ""
#             else:
#                 speech_flamingo = "not generated"
#                 tone_flamingo = "not generated"
#                 flamingo_raw = ""

#             intermediate_record = {
#                 "id": sample_id,
#                 "dataset": dataset_name,
#                 "split": split,
#                 "index": idx,

#                 "source_video": str(video_path),
#                 "audio_path": str(final_audio_path),
#                 "original_audio_path": str(wav_path),
#                 "speech_only_audio_path": None if speech_only_build is None else speech_only_build["audio_path"],

#                 "utterance": utterance,
#                 "emotion": emotion,

#                 "whisper_asr_text": whisper_asr_text,

#                 # Avoid storing full Whisper segment-level output by default because it can be large.
#                 "whisper_raw_language": whisper_raw.get("language") if isinstance(whisper_raw, dict) else None,

#                 "speech_flamingo": speech_flamingo,
#                 "tone_flamingo": tone_flamingo,
#                 "flamingo_raw": flamingo_raw,

#                 "parselmouth_features": acoustic_features,
#                 "parselmouth_acoustic_summary": acoustic_summary,

#                 "start": 0.0,
#                 "end": round(final_audio_duration, 3),
#                 "speech_timestamps_final": continuous_build["speech_timestamps_crop"],

#                 "original_audio_start": 0.0,
#                 "original_audio_end": round(duration, 3),
#                 "crop_start_original_audio": continuous_build["crop_start_original_audio"],
#                 "crop_end_original_audio": continuous_build["crop_end_original_audio"],
#                 "speech_timestamps_original": speech_timestamps_original,

#                 "speech_stats": speech_stats,
#                 "filter_reason": filter_reason,

#                 "metadata": row,
#             }

#             f_out.write(json_dumps(intermediate_record) + "\n")
#             written_count += 1

#             if written_count % 25 == 0:
#                 print(
#                     f"[PASS 1] Written {written_count} intermediate records | "
#                     f"skipped={skipped_count} | id={sample_id}"
#                 )

#     print("=" * 80)
#     print("Pass 1 complete.")
#     print(f"Intermediate JSONL: {intermediate_jsonl}")
#     print(f"Pass-1 skipped JSONL: {pass1_skipped_jsonl}")
#     print(f"Intermediate records written: {written_count}")
#     print(f"Pass-1 skipped: {skipped_count}")
#     print("=" * 80)

#     # Important memory cleanup before Qwen.
#     cleanup_torch_models(
#         whisper_model,
#         flamingo_model,
#         flamingo_processor,
#         vad_model,
#     )

#     return intermediate_jsonl, pass1_skipped_jsonl


# # ============================================================
# # Pass 2: Qwen-only final extraction + validation
# # ============================================================

# def build_dfew_mafw_qwen_final_pass(
#     intermediate_jsonl: Path,
#     output_root: Path,
#     dataset_name: str,
#     split: str = "train",

#     use_text_llm_extractor: bool = True,
#     use_final_validator: bool = True,
#     text_llm_model_id: str = "Qwen/Qwen2.5-14B-Instruct",

#     keep_flagged_samples: bool = True,
#     skip_validator_skip_samples: bool = True,
# ):
#     """
#     Second pass:
#     - loads Qwen only after Whisper/Flamingo have been removed
#     - extracts final speech/tone using Qwen
#     - validates keep/flag/skip
#     - writes final JSONL
#     """
#     output_jsonl = output_root / f"{dataset_name.lower()}_{split}_validated_audio_timeline.jsonl"
#     flagged_jsonl = output_root / f"{dataset_name.lower()}_{split}_flagged.jsonl"
#     skipped_jsonl = output_root / f"{dataset_name.lower()}_{split}_qwen_skipped.jsonl"

#     if use_text_llm_extractor or use_final_validator:
#         print("Loading Qwen/text LLM for final pass...")
#         model_llm, tokenizer_llm = load_text_llm(
#             model_id=text_llm_model_id,
#         )
#     else:
#         model_llm, tokenizer_llm = None, None

#     kept_count = 0
#     flagged_count = 0
#     skipped_count = 0

#     with (
#         intermediate_jsonl.open("r", encoding="utf-8") as f_in,
#         output_jsonl.open("w", encoding="utf-8") as f_out,
#         flagged_jsonl.open("w", encoding="utf-8") as f_flag,
#         skipped_jsonl.open("w", encoding="utf-8") as f_skip,
#     ):
#         for line_idx, line in enumerate(f_in):
#             if not line.strip():
#                 continue

#             rec = json.loads(line)
#             sample_id = rec["id"]

#             whisper_asr_text = rec.get("whisper_asr_text", "")
#             flamingo_raw = rec.get("flamingo_raw", "")
#             speech_flamingo = rec.get("speech_flamingo", "unclear speech")
#             tone_flamingo = rec.get("tone_flamingo", "unclear vocal tone")
#             acoustic_summary = rec.get("parselmouth_acoustic_summary", "acoustic features unavailable")
#             acoustic_features = rec.get("parselmouth_features", {})
#             speech_stats = rec.get("speech_stats", {})
#             emotion = rec.get("emotion")
#             utterance = rec.get("utterance", "")

#             if use_text_llm_extractor and str(flamingo_raw).strip():
#                 try:
#                     final_speech, final_tone, llm_raw_extraction = extract_speech_and_tone_with_llm(
#                         text=flamingo_raw,
#                         acoustic_summary=acoustic_summary,
#                         acoustic_features=acoustic_features,
#                         whisper_asr_text=whisper_asr_text,
#                         model_llm=model_llm,
#                         tokenizer=tokenizer_llm,
#                     )
#                 except Exception as ex:
#                     print(f"[WARN] Qwen speech/tone extraction failed for {sample_id}: {ex}")
#                     final_speech = speech_flamingo
#                     final_tone = tone_flamingo
#                     llm_raw_extraction = ""
#             else:
#                 final_speech = speech_flamingo
#                 final_tone = tone_flamingo
#                 llm_raw_extraction = ""

#             if use_final_validator:
#                 try:
#                     validator_result, validator_raw = validate_sample_with_llm(
#                         dataset_name=dataset_name,
#                         emotion=emotion,
#                         whisper_asr_text=whisper_asr_text,
#                         flamingo_speech=speech_flamingo,
#                         flamingo_tone=tone_flamingo,
#                         flamingo_raw=flamingo_raw,
#                         final_speech=final_speech,
#                         final_tone=final_tone,
#                         speech_stats=speech_stats,
#                         acoustic_summary=acoustic_summary,
#                         acoustic_features=acoustic_features,
#                         model_llm=model_llm,
#                         tokenizer=tokenizer_llm,
#                     )
#                 except Exception as ex:
#                     print(f"[WARN] Qwen validator failed for {sample_id}: {ex}")
#                     validator_result = heuristic_validate_sample(
#                         whisper_asr_text=whisper_asr_text,
#                         final_speech=final_speech,
#                         final_tone=final_tone,
#                         speech_stats=speech_stats,
#                     )
#                     validator_result["validator_error"] = str(ex)
#                     validator_raw = ""
#             else:
#                 validator_result = heuristic_validate_sample(
#                     whisper_asr_text=whisper_asr_text,
#                     final_speech=final_speech,
#                     final_tone=final_tone,
#                     speech_stats=speech_stats,
#                 )
#                 validator_raw = ""

#             keep_status = str(validator_result.get("keep_status", "flag")).strip().lower()
#             if keep_status not in {"keep", "flag", "skip"}:
#                 keep_status = "flag"
#                 validator_result["keep_status"] = "flag"
#                 validator_result["reason"] = f"invalid_keep_status_normalized; {validator_result.get('reason', '')}"

#             if keep_status == "skip" and skip_validator_skip_samples:
#                 skipped_count += 1
#                 skip_record = {
#                     "id": sample_id,
#                     "index": rec.get("index"),
#                     "source_video": rec.get("source_video"),
#                     "audio_path": rec.get("original_audio_path"),
#                     "continuous_audio_path": rec.get("audio_path"),
#                     "reason": "validator_skip",
#                     "validator_result": validator_result,
#                     "validator_raw": validator_raw,
#                     "speech_stats": speech_stats,
#                     "whisper_asr_text": whisper_asr_text,
#                     "flamingo_raw": flamingo_raw,
#                     "metadata": rec.get("metadata", {}),
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Qwen validator skip {sample_id}: {validator_result.get('reason', '')}")
#                 continue

#             if keep_status == "flag" and not keep_flagged_samples:
#                 skipped_count += 1
#                 skip_record = {
#                     "id": sample_id,
#                     "index": rec.get("index"),
#                     "source_video": rec.get("source_video"),
#                     "audio_path": rec.get("original_audio_path"),
#                     "continuous_audio_path": rec.get("audio_path"),
#                     "reason": "validator_flag_not_kept",
#                     "validator_result": validator_result,
#                     "validator_raw": validator_raw,
#                     "speech_stats": speech_stats,
#                     "metadata": rec.get("metadata", {}),
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Qwen validator flag not kept {sample_id}: {validator_result.get('reason', '')}")
#                 continue

#             event = {
#                 "type": "speech_emotion",
#                 "dataset": dataset_name,
#                 "split": split,

#                 "id": sample_id,
#                 "index": rec.get("index"),
#                 "source_video": rec.get("source_video"),

#                 "speaker": "speaker1",

#                 # If annotation has text, keep it. Otherwise use extracted final speech.
#                 "utterance": utterance,
#                 "speech": final_speech,
#                 "tone": final_tone,
#                 "emotion": emotion,

#                 "whisper_asr_text": whisper_asr_text,

#                 "speech_flamingo": speech_flamingo,
#                 "tone_flamingo": tone_flamingo,
#                 "flamingo_raw": flamingo_raw,

#                 "speech_llm_extracted": final_speech,
#                 "tone_llm_extracted": final_tone,
#                 "llm_raw_extraction": llm_raw_extraction,

#                 "parselmouth_features": acoustic_features,
#                 "parselmouth_acoustic_summary": acoustic_summary,

#                 "validator_result": validator_result,
#                 "validator_raw": validator_raw,

#                 # final continuous crop timeline
#                 "start": rec.get("start", 0.0),
#                 "end": rec.get("end"),
#                 "speech_timestamps_final": rec.get("speech_timestamps_final", []),

#                 # original audio timeline
#                 "original_audio_start": rec.get("original_audio_start", 0.0),
#                 "original_audio_end": rec.get("original_audio_end"),
#                 "crop_start_original_audio": rec.get("crop_start_original_audio"),
#                 "crop_end_original_audio": rec.get("crop_end_original_audio"),
#                 "speech_timestamps_original": rec.get("speech_timestamps_original", []),

#                 "speech_stats": speech_stats,
#                 "filter_reason": rec.get("filter_reason"),

#                 "audio_path": rec.get("original_audio_path"),
#                 "continuous_audio_path": rec.get("audio_path"),
#                 "speech_only_audio_path": rec.get("speech_only_audio_path"),

#                 "cleaning_status": "continuous_crop_validated_qwen_final_pass",
#                 "metadata": rec.get("metadata", {}),
#             }

#             event["text"] = build_target_text(event)

#             final_record = {
#                 "id": sample_id,
#                 "dataset": dataset_name,
#                 "split": split,
#                 "source_video": rec.get("source_video"),

#                 # main training audio
#                 "audio_path": rec.get("audio_path"),

#                 # original full extracted audio
#                 "original_audio_path": rec.get("original_audio_path"),

#                 # optional audit only
#                 "speech_only_audio_path": rec.get("speech_only_audio_path"),

#                 "events": [event],
#                 "target_text": event["text"],
#                 "instruction": (
#                     "Describe the timestamped speech, vocal tone, "
#                     "and affective event in the audio."
#                 ),
#             }

#             if keep_status == "flag":
#                 flagged_count += 1
#                 f_flag.write(json_dumps(final_record) + "\n")

#             f_out.write(json_dumps(final_record) + "\n")
#             kept_count += 1

#             if kept_count % 25 == 0:
#                 print(
#                     f"[PASS 2] Written {kept_count} final records | "
#                     f"flagged={flagged_count} | skipped={skipped_count} | id={sample_id}"
#                 )

#     print("=" * 80)
#     print("Pass 2 complete.")
#     print(f"Saved final JSONL: {output_jsonl}")
#     print(f"Saved flagged log: {flagged_jsonl}")
#     print(f"Saved Qwen skipped log: {skipped_jsonl}")
#     print(f"Kept final: {kept_count}")
#     print(f"Flagged final: {flagged_count}")
#     print(f"Qwen skipped: {skipped_count}")
#     print("=" * 80)

#     cleanup_torch_models(model_llm, tokenizer_llm)

#     return output_jsonl, flagged_jsonl, skipped_jsonl


# # ============================================================
# # Combined wrapper: pass 1, cleanup, pass 2
# # ============================================================

# def build_video_emotion_audio_timeline(
#     dataset_name: str,
#     annotation_csv: Path,
#     video_root: Path,
#     output_root: Path,
#     split: str = "train",
#     sr: int = 16000,

#     video_column_candidates=(
#         "video",
#         "video_name",
#         "file",
#         "file_name",
#         "path",
#         "clip",
#         "clip_name",
#     ),
#     id_column_candidates=(
#         "id",
#         "video_id",
#         "clip_id",
#         "name",
#         "video_name",
#     ),
#     text_column_candidates=(
#         "text",
#         "caption",
#         "description",
#         "utterance",
#         "transcript",
#         "english_description",
#         "description_en",
#     ),
#     emotion_column_candidates=(
#         "emotion",
#         "label",
#         "expression",
#         "category",
#         "single_label",
#         "compound_label",
#     ),

#     max_samples: int | None = None,

#     # VAD
#     vad_threshold: float = 0.30,
#     min_speech_duration_ms: int = 150,
#     min_silence_duration_ms: int = 300,
#     speech_pad_ms: int = 80,

#     # Cropping
#     continuous_left_pad_sec: float = 0.05,
#     continuous_right_pad_sec: float = 0.08,
#     build_speech_only_audit_audio: bool = True,
#     speech_only_merge_gap_sec: float = 0.10,
#     speech_only_silence_between_segments_sec: float = 0.08,

#     # Filtering
#     enable_speech_filtering: bool = True,
#     min_clip_duration_sec: float = 0.7,
#     min_total_speech_sec: float = 0.6,
#     min_longest_segment_sec: float = 0.35,
#     min_speech_ratio: float = 0.05,
#     max_speech_ratio: float | None = None,
#     min_speech_rms_db: float = -48.0,
#     min_speech_peak_db: float = -38.0,

#     # Whisper
#     use_whisper: bool = True,
#     whisper_model_name: str = "large-v3",

#     # Flamingo
#     use_flamingo: bool = True,
#     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

#     # Qwen cleaner + validator
#     use_text_llm_extractor: bool = True,
#     use_final_validator: bool = True,
#     text_llm_model_id: str = "Qwen/Qwen2.5-14B-Instruct",

#     keep_flagged_samples: bool = True,
#     skip_validator_skip_samples: bool = True,

#     overwrite_audio: bool = False,
# ):
#     """
#     Full two-pass pipeline.

#     Pass 1:
#         VAD + Whisper + Flamingo + acoustic features
#         Writes intermediate JSONL
#         Removes Whisper/Flamingo/VAD from memory

#     Pass 2:
#         Loads Qwen
#         Runs final speech/tone extraction and validation
#         Writes final JSONL
#     """
#     intermediate_jsonl, pass1_skipped_jsonl = build_dfew_mafw_intermediate_pass(
#         dataset_name=dataset_name,
#         annotation_csv=annotation_csv,
#         video_root=video_root,
#         output_root=output_root,
#         split=split,
#         sr=sr,

#         video_column_candidates=video_column_candidates,
#         id_column_candidates=id_column_candidates,
#         text_column_candidates=text_column_candidates,
#         emotion_column_candidates=emotion_column_candidates,

#         max_samples=max_samples,

#         vad_threshold=vad_threshold,
#         min_speech_duration_ms=min_speech_duration_ms,
#         min_silence_duration_ms=min_silence_duration_ms,
#         speech_pad_ms=speech_pad_ms,

#         continuous_left_pad_sec=continuous_left_pad_sec,
#         continuous_right_pad_sec=continuous_right_pad_sec,
#         build_speech_only_audit_audio=build_speech_only_audit_audio,
#         speech_only_merge_gap_sec=speech_only_merge_gap_sec,
#         speech_only_silence_between_segments_sec=speech_only_silence_between_segments_sec,

#         enable_speech_filtering=enable_speech_filtering,
#         min_clip_duration_sec=min_clip_duration_sec,
#         min_total_speech_sec=min_total_speech_sec,
#         min_longest_segment_sec=min_longest_segment_sec,
#         min_speech_ratio=min_speech_ratio,
#         max_speech_ratio=max_speech_ratio,
#         min_speech_rms_db=min_speech_rms_db,
#         min_speech_peak_db=min_speech_peak_db,

#         use_whisper=use_whisper,
#         whisper_model_name=whisper_model_name,

#         use_flamingo=use_flamingo,
#         flamingo_model_id=flamingo_model_id,

#         overwrite_audio=overwrite_audio,
#     )

#     output_jsonl, flagged_jsonl, qwen_skipped_jsonl = build_dfew_mafw_qwen_final_pass(
#         intermediate_jsonl=intermediate_jsonl,
#         output_root=output_root,
#         dataset_name=dataset_name,
#         split=split,

#         use_text_llm_extractor=use_text_llm_extractor,
#         use_final_validator=use_final_validator,
#         text_llm_model_id=text_llm_model_id,

#         keep_flagged_samples=keep_flagged_samples,
#         skip_validator_skip_samples=skip_validator_skip_samples,
#     )

#     return {
#         "intermediate_jsonl": intermediate_jsonl,
#         "pass1_skipped_jsonl": pass1_skipped_jsonl,
#         "output_jsonl": output_jsonl,
#         "flagged_jsonl": flagged_jsonl,
#         "qwen_skipped_jsonl": qwen_skipped_jsonl,
#     }


# # ============================================================
# # Example usage
# # ============================================================

# if __name__ == "__main__":

#     # Example 1: DFEW CSV
#     build_video_emotion_audio_timeline(
#         dataset_name="DFEW",
#         annotation_csv=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/DFEW/train_set_1.csv"),
#         video_root=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/DFEW"),
#         output_root=Path("./dfew_validated_audio_timeline"),
#         split="train",

#         video_column_candidates=("video",),
#         emotion_column_candidates=("emotion",),

#         sr=16000,
#         max_samples=20,

#         # VAD
#         vad_threshold=0.30,
#         min_speech_duration_ms=150,
#         min_silence_duration_ms=300,
#         speech_pad_ms=80,

#         # Continuous crop is the main training audio.
#         continuous_left_pad_sec=0.05,
#         continuous_right_pad_sec=0.08,

#         # Optional audit audio only.
#         build_speech_only_audit_audio=True,
#         speech_only_merge_gap_sec=0.10,
#         speech_only_silence_between_segments_sec=0.08,

#         # Filtering
#         enable_speech_filtering=True,
#         min_clip_duration_sec=0.7,
#         min_total_speech_sec=0.6,
#         min_longest_segment_sec=0.35,
#         min_speech_ratio=0.05,
#         max_speech_ratio=None,
#         min_speech_rms_db=-48.0,
#         min_speech_peak_db=-38.0,

#         # Pass 1 models
#         use_whisper=True,
#         whisper_model_name="large-v3",

#         use_flamingo=True,
#         flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

#         # Pass 2 model, loaded only after Whisper/Flamingo are removed.
#         use_text_llm_extractor=True,
#         use_final_validator=True,
#         text_llm_model_id="Qwen/Qwen2.5-14B-Instruct",

#         keep_flagged_samples=True,
#         skip_validator_skip_samples=True,

#         overwrite_audio=False,
#     )

#     # Example 2: MAFW TXT rows like: 03747.mp4 anger
#     # build_video_emotion_audio_timeline(
#     #     dataset_name="MAFW",
#     #     annotation_csv=Path("./MAFW/train.txt"),
#     #     video_root=Path("./MAFW/videos"),
#     #     output_root=Path("./mafw_validated_audio_timeline"),
#     #     split="train",
#     #
#     #     video_column_candidates=("video",),
#     #     emotion_column_candidates=("emotion",),
#     #
#     #     sr=16000,
#     #     max_samples=None,
#     #
#     #     vad_threshold=0.30,
#     #     min_speech_duration_ms=150,
#     #     min_silence_duration_ms=300,
#     #     speech_pad_ms=80,
#     #
#     #     continuous_left_pad_sec=0.05,
#     #     continuous_right_pad_sec=0.08,
#     #
#     #     enable_speech_filtering=True,
#     #     min_clip_duration_sec=0.7,
#     #     min_total_speech_sec=0.6,
#     #     min_longest_segment_sec=0.35,
#     #     min_speech_ratio=0.05,
#     #     min_speech_rms_db=-48.0,
#     #     min_speech_peak_db=-38.0,
#     #
#     #     use_whisper=True,
#     #     whisper_model_name="large-v3",
#     #
#     #     use_flamingo=True,
#     #     flamingo_model_id="nvidia/audio-flamingo-next-think-hf",
#     #
#     #     use_text_llm_extractor=True,
#     #     use_final_validator=True,
#     #     text_llm_model_id="Qwen/Qwen2.5-14B-Instruct",
#     #
#     #     keep_flagged_samples=True,
#     #     skip_validator_skip_samples=True,
#     #
#     #     overwrite_audio=False,
#     # )


# from pathlib import Path
# import json
# import re
# import subprocess
# import math
# import tempfile

# import numpy as np
# import pandas as pd
# import soundfile as sf
# import torch
# import parselmouth

# from transformers import AutoTokenizer, AutoModelForCausalLM


# # ============================================================
# # Generic helpers
# # ============================================================

# def make_safe_id(x: str) -> str:
#     x = str(x)
#     x = Path(x).stem
#     x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
#     return x


# def safe_get(row, possible_keys, default=None):
#     for key in possible_keys:
#         if key in row and pd.notna(row[key]):
#             return row[key]
#     return default


# def safe_float(x, default=0.0):
#     try:
#         if x is None:
#             return default
#         x = float(x)
#         if math.isnan(x) or math.isinf(x):
#             return default
#         return x
#     except Exception:
#         return default


# def normalize_text(text: str) -> str:
#     text = str(text).lower()
#     text = re.sub(r"[^a-z0-9\s']", " ", text)
#     text = re.sub(r"\s+", " ", text).strip()
#     return text


# def tokenize_text(text: str):
#     text = normalize_text(text)
#     return [] if not text else text.split()


# def find_video_path(video_root: Path, video_name: str):
#     video_name = str(video_name)

#     candidates = [
#         video_root / video_name,
#         video_root / f"{video_name}.mp4",
#         video_root / f"{video_name}.avi",
#         video_root / f"{video_name}.mov",
#         video_root / f"{video_name}.mkv",
#         video_root / f"{video_name}.webm",
#     ]

#     for path in candidates:
#         if path.exists():
#             return path

#     stem = Path(video_name).stem
#     video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

#     for m in video_root.rglob(f"{stem}.*"):
#         if m.suffix.lower() in video_exts:
#             return m

#     return None


# def extract_audio(video_path: Path, wav_path: Path, sr: int = 16000, overwrite: bool = False):
#     wav_path.parent.mkdir(parents=True, exist_ok=True)

#     if wav_path.exists() and not overwrite:
#         return True

#     cmd = [
#         "ffmpeg", "-y",
#         "-i", str(video_path),
#         "-vn",
#         "-ac", "1",
#         "-ar", str(sr),
#         str(wav_path),
#     ]

#     try:
#         subprocess.run(
#             cmd,
#             check=True,
#             stdout=subprocess.DEVNULL,
#             stderr=subprocess.DEVNULL,
#         )
#         return wav_path.exists()
#     except subprocess.CalledProcessError:
#         return False


# def load_wav_mono(wav_path: Path):
#     y, sr = sf.read(wav_path, dtype="float32")
#     if y.ndim > 1:
#         y = y.mean(axis=1)
#     return y, sr


# def write_wav(wav_path: Path, y: np.ndarray, sr: int):
#     wav_path.parent.mkdir(parents=True, exist_ok=True)
#     sf.write(wav_path, y.astype(np.float32), sr)


# def rms_db(y: np.ndarray, eps: float = 1e-8) -> float:
#     if y is None or len(y) == 0:
#         return -100.0
#     rms = np.sqrt(np.mean(y ** 2))
#     return float(20 * np.log10(rms + eps))


# def peak_db(y: np.ndarray, eps: float = 1e-8) -> float:
#     if y is None or len(y) == 0:
#         return -100.0
#     peak = np.max(np.abs(y))
#     return float(20 * np.log10(peak + eps))


# def interval_duration(intervals):
#     return round(sum(max(0.0, x["end"] - x["start"]) for x in intervals), 3)


# def merge_intervals(intervals, gap_sec=0.10):
#     if len(intervals) == 0:
#         return []

#     intervals = sorted(intervals, key=lambda x: x["start"])
#     merged = [dict(intervals[0])]

#     for seg in intervals[1:]:
#         prev = merged[-1]
#         if seg["start"] - prev["end"] <= gap_sec:
#             prev["end"] = max(prev["end"], seg["end"])
#             prev.setdefault("merged_from", []).append({
#                 "start": seg["start"],
#                 "end": seg["end"],
#             })
#         else:
#             merged.append(dict(seg))

#     return merged


# def json_dumps(x):
#     return json.dumps(x, ensure_ascii=False)


# # ============================================================
# # Emotion label normalization
# # ============================================================

# DFEW_EMOTION_MAP = {
#     "1": "happy",
#     "2": "sad",
#     "3": "neutral",
#     "4": "angry",
#     "5": "surprise",
#     "6": "disgust",
#     "7": "fear",
# }

# EMOTION_NORMALIZATION_MAP = {
#     "happiness": "happy",
#     "sadness": "sad",
#     "anger": "angry",
#     "surprised": "surprise",
#     "neutrality": "neutral",
# }


# def normalize_emotion_label(x, dataset_name: str):
#     """
#     Normalize emotion labels while preserving unknown/custom labels.

#     For DFEW numeric labels:
#         1 happy, 2 sad, 3 neutral, 4 angry, 5 surprise, 6 disgust, 7 fear
#     """
#     if x is None:
#         return None

#     try:
#         if pd.isna(x):
#             return None
#     except Exception:
#         pass

#     label = str(x).strip()
#     if not label:
#         return None

#     try:
#         f = float(label)
#         if f.is_integer():
#             label_numeric = str(int(f))
#         else:
#             label_numeric = label
#     except Exception:
#         label_numeric = label

#     if str(dataset_name).upper() == "DFEW" and label_numeric in DFEW_EMOTION_MAP:
#         return DFEW_EMOTION_MAP[label_numeric]

#     low = label.lower().strip()
#     return EMOTION_NORMALIZATION_MAP.get(low, low)



# # ============================================================
# # Speech source selection
# # ============================================================

# def looks_like_bad_transcript(text: str):
#     """
#     Lightweight transcript sanity check.

#     This does not decide correctness. It only catches obviously useless or
#     boilerplate transcripts that Whisper/Flamingo sometimes produce.
#     """
#     text = str(text or "").strip()
#     text_norm = normalize_text(text)
#     tokens = tokenize_text(text_norm)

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

#     if len(tokens) == 1 and tokens[0] in {"uh", "um", "ah", "oh", "hmm", "hm"}:
#         return True

#     return False


# def choose_primary_speech_reference(
#     whisper_asr_text: str,
#     flamingo_speech: str = "",
# ):
#     """
#     Always use Whisper as the speech source.

#     Policy:
#     - Whisper is the only transcript authority.
#     - Flamingo speech is never used as transcript fallback.
#     - If Whisper is empty/invalid, the sample is skipped in pass 2.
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


# # ============================================================
# # Whisper language helpers
# # ============================================================

# def is_english_language_code(lang):
#     if lang is None:
#         return False
#     lang = str(lang).strip().lower()
#     return lang in {"en", "eng", "english"}


# def should_force_flag_non_english_disagreement(whisper_language, agreement_ok):
#     """
#     If Whisper detects non-English speech, substantial Whisper-Flamingo
#     disagreement should not skip the sample. Instead, keep but flag.
#     """
#     return (not agreement_ok) and (not is_english_language_code(whisper_language))


# # ============================================================
# # Whisper-Flamingo speech agreement
# # ============================================================

# def token_overlap_stats_for_agreement(a_text: str, b_text: str):
#     """
#     Compare two transcript-like strings using token overlap and sequence similarity.

#     This is used to decide whether Flamingo's speech evidence is compatible with Whisper.
#     If disagreement is substantial, we skip the sample because Flamingo's tone may also
#     be unreliable for that clip.
#     """
#     a_tokens = tokenize_text(a_text)
#     b_tokens = tokenize_text(b_text)

#     if len(a_tokens) == 0 or len(b_tokens) == 0:
#         return {
#             "a_tokens": a_tokens,
#             "b_tokens": b_tokens,
#             "matched_tokens": [],
#             "precision_a_to_b": 0.0,
#             "recall_a_to_b": 0.0,
#             "f1": 0.0,
#             "sequence_similarity": 0.0,
#             "num_a_tokens": len(a_tokens),
#             "num_b_tokens": len(b_tokens),
#             "length_ratio": 0.0,
#         }

#     a_set = set(a_tokens)
#     b_set = set(b_tokens)
#     matched = sorted(a_set.intersection(b_set))

#     precision = len(matched) / max(1, len(a_set))
#     recall = len(matched) / max(1, len(b_set))
#     f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

#     a_norm = " ".join(a_tokens)
#     b_norm = " ".join(b_tokens)

#     import difflib
#     seq_sim = difflib.SequenceMatcher(None, a_norm, b_norm).ratio()
#     length_ratio = min(len(a_tokens), len(b_tokens)) / max(1, max(len(a_tokens), len(b_tokens)))

#     return {
#         "a_tokens": a_tokens,
#         "b_tokens": b_tokens,
#         "matched_tokens": matched,
#         "precision_a_to_b": round(precision, 4),
#         "recall_a_to_b": round(recall, 4),
#         "f1": round(f1, 4),
#         "sequence_similarity": round(seq_sim, 4),
#         "num_a_tokens": len(a_tokens),
#         "num_b_tokens": len(b_tokens),
#         "length_ratio": round(length_ratio, 4),
#     }


# def check_whisper_flamingo_speech_agreement(
#     whisper_asr_text: str,
#     flamingo_speech_for_agreement: str,
#     primary_speech_source: str,
#     has_flamingo_quoted_speech: bool,
#     min_agreement_f1: float = 0.35,
#     min_sequence_similarity: float = 0.35,
#     min_length_ratio: float = 0.35,
#     min_tokens_for_agreement_check: int = 2,
# ):
#     """
#     Decide whether Whisper and Flamingo quoted speech differ too much.

#     Important:
#     - We compare Whisper only with quoted speech extracted from Flamingo output.
#     - We do not compare against Flamingo's full descriptive output.
#     - If Flamingo has no quoted speech, we accept the sample but flag it.
#     """
#     whisper = str(whisper_asr_text or "").strip()
#     flamingo = str(flamingo_speech_for_agreement or "").strip()

#     whisper_bad = looks_like_bad_transcript(whisper)
#     flamingo_bad = looks_like_bad_transcript(flamingo)

#     stats = token_overlap_stats_for_agreement(
#         a_text=whisper,
#         b_text=flamingo,
#     )

#     agreement = {
#         "whisper_bad": whisper_bad,
#         "flamingo_bad": flamingo_bad,
#         "has_flamingo_quoted_speech": bool(has_flamingo_quoted_speech),
#         "primary_speech_source": primary_speech_source,
#         "min_agreement_f1": min_agreement_f1,
#         "min_sequence_similarity": min_sequence_similarity,
#         "min_length_ratio": min_length_ratio,
#         "min_tokens_for_agreement_check": min_tokens_for_agreement_check,
#         **stats,
#     }

#     if not has_flamingo_quoted_speech:
#         agreement["status"] = "accepted_but_flag_no_flamingo_quoted_speech"
#         agreement["reason"] = "flamingo_output_has_no_quoted_speech_for_agreement"
#         agreement["force_flag"] = True
#         return True, agreement

#     if whisper_bad:
#         agreement["status"] = "not_checked_whisper_weak"
#         agreement["reason"] = "whisper_transcript_is_weak_or_unclear"
#         agreement["force_flag"] = True
#         return True, agreement

#     if flamingo_bad:
#         agreement["status"] = "accepted_but_flag_flamingo_quoted_speech_weak"
#         agreement["reason"] = "flamingo_quoted_speech_is_weak_or_unclear"
#         agreement["force_flag"] = True
#         return True, agreement

#     if (
#         stats["num_a_tokens"] < min_tokens_for_agreement_check
#         or stats["num_b_tokens"] < min_tokens_for_agreement_check
#     ):
#         agreement["status"] = "not_checked_too_short"
#         agreement["reason"] = "too_few_tokens_for_reliable_agreement"
#         agreement["force_flag"] = False
#         return True, agreement

#     ok = (
#         stats["f1"] >= min_agreement_f1
#         or stats["sequence_similarity"] >= min_sequence_similarity
#     ) and stats["length_ratio"] >= min_length_ratio

#     if ok:
#         agreement["status"] = "agree"
#         agreement["reason"] = "whisper_and_flamingo_quoted_speech_are_compatible"
#         agreement["force_flag"] = False
#     else:
#         agreement["status"] = "substantial_disagreement"
#         agreement["reason"] = "whisper_and_flamingo_quoted_speech_differ_substantially"
#         agreement["force_flag"] = False

#     return ok, agreement


# # ============================================================
# # Audio statistics and filtering
# # ============================================================

# def summarize_speech_segments(speech_timestamps_sec, duration: float):
#     segment_durations = [
#         max(0.0, seg["end"] - seg["start"])
#         for seg in speech_timestamps_sec
#     ]

#     total_speech_duration = float(sum(segment_durations))
#     longest_speech_segment = float(max(segment_durations)) if segment_durations else 0.0
#     speech_ratio = float(total_speech_duration / duration) if duration > 0 else 0.0

#     gaps = []
#     if speech_timestamps_sec:
#         sorted_segs = sorted(speech_timestamps_sec, key=lambda x: x["start"])
#         prev_end = 0.0
#         for seg in sorted_segs:
#             if seg["start"] > prev_end:
#                 gaps.append(seg["start"] - prev_end)
#             prev_end = max(prev_end, seg["end"])
#         if duration > prev_end:
#             gaps.append(duration - prev_end)

#     return {
#         "num_speech_segments": len(segment_durations),
#         "total_speech_duration": round(total_speech_duration, 3),
#         "longest_speech_segment": round(longest_speech_segment, 3),
#         "speech_ratio": round(speech_ratio, 4),
#         "max_non_speech_gap": round(max(gaps), 3) if gaps else 0.0,
#     }


# def should_keep_audio(
#     duration: float,
#     y_original: np.ndarray,
#     y_speech_concat: np.ndarray,
#     speech_timestamps_sec,
#     min_clip_duration_sec: float = 0.7,
#     min_total_speech_sec: float = 0.6,
#     min_longest_segment_sec: float = 0.35,
#     min_speech_ratio: float = 0.05,
#     max_speech_ratio: float | None = None,
#     min_speech_rms_db: float = -48.0,
#     min_speech_peak_db: float = -38.0,
# ):
#     speech_stats = summarize_speech_segments(speech_timestamps_sec, duration)

#     energy_stats = {
#         "original_rms_db": round(rms_db(y_original), 2),
#         "speech_rms_db": round(rms_db(y_speech_concat), 2),
#         "speech_peak_db": round(peak_db(y_speech_concat), 2),
#     }

#     stats = {
#         **speech_stats,
#         **energy_stats,
#         "duration": round(duration, 3),
#     }

#     if duration < min_clip_duration_sec:
#         return False, "clip_too_short", stats

#     if speech_stats["total_speech_duration"] < min_total_speech_sec:
#         return False, "too_little_total_speech", stats

#     if speech_stats["longest_speech_segment"] < min_longest_segment_sec:
#         return False, "speech_too_fragmented", stats

#     if speech_stats["speech_ratio"] < min_speech_ratio:
#         return False, "speech_ratio_too_low", stats

#     if max_speech_ratio is not None and speech_stats["speech_ratio"] > max_speech_ratio:
#         return False, "speech_ratio_too_high", stats

#     if energy_stats["speech_rms_db"] < min_speech_rms_db:
#         return False, "speech_too_quiet_rms", stats

#     if energy_stats["speech_peak_db"] < min_speech_peak_db:
#         return False, "speech_too_quiet_peak", stats

#     return True, "keep", stats


# # ============================================================
# # Silero VAD
# # ============================================================

# def load_silero_vad():
#     model, utils = torch.hub.load(
#         repo_or_dir="snakers4/silero-vad",
#         model="silero_vad",
#         trust_repo=True,
#     )

#     (
#         get_speech_timestamps,
#         save_audio,
#         read_audio,
#         VADIterator,
#         collect_chunks,
#     ) = utils

#     return model, get_speech_timestamps, read_audio


# def get_speech_timestamps_silero(
#     wav_path: Path,
#     model,
#     get_speech_timestamps,
#     read_audio,
#     sr: int = 16000,
#     threshold: float = 0.30,
#     min_speech_duration_ms: int = 150,
#     min_silence_duration_ms: int = 300,
#     speech_pad_ms: int = 80,
# ):
#     wav = read_audio(str(wav_path), sampling_rate=sr)

#     speech_timestamps = get_speech_timestamps(
#         wav,
#         model,
#         sampling_rate=sr,
#         threshold=threshold,
#         min_speech_duration_ms=min_speech_duration_ms,
#         min_silence_duration_ms=min_silence_duration_ms,
#         speech_pad_ms=speech_pad_ms,
#     )

#     return [
#         {
#             "start": round(seg["start"] / sr, 3),
#             "end": round(seg["end"] / sr, 3),
#         }
#         for seg in speech_timestamps
#     ]


# def build_speech_concat_array(y_full: np.ndarray, sr: int, speech_timestamps_sec):
#     chunks = []

#     for seg in speech_timestamps_sec:
#         s = max(0, int(round(seg["start"] * sr)))
#         e = min(len(y_full), int(round(seg["end"] * sr)))
#         if e > s:
#             chunks.append(y_full[s:e].astype(np.float32))

#     if not chunks:
#         return np.zeros(0, dtype=np.float32)

#     return np.concatenate(chunks, axis=0)


# def build_continuous_speech_crop(
#     y_full: np.ndarray,
#     sr: int,
#     speech_timestamps_sec,
#     out_wav_path: Path,
#     left_pad_sec: float = 0.05,
#     right_pad_sec: float = 0.08,
# ):
#     if len(speech_timestamps_sec) == 0:
#         return None

#     speech_timestamps_sec = sorted(speech_timestamps_sec, key=lambda x: x["start"])

#     audio_duration = len(y_full) / sr
#     crop_start = max(0.0, speech_timestamps_sec[0]["start"] - left_pad_sec)
#     crop_end = min(audio_duration, speech_timestamps_sec[-1]["end"] + right_pad_sec)

#     if crop_end <= crop_start:
#         return None

#     s = max(0, int(round(crop_start * sr)))
#     e = min(len(y_full), int(round(crop_end * sr)))
#     if e <= s:
#         return None

#     y_crop = y_full[s:e].astype(np.float32)
#     write_wav(out_wav_path, y_crop, sr)

#     speech_timestamps_crop = []
#     for seg in speech_timestamps_sec:
#         inter_start = max(seg["start"], crop_start)
#         inter_end = min(seg["end"], crop_end)
#         if inter_end <= inter_start:
#             continue

#         speech_timestamps_crop.append({
#             "start": round(inter_start - crop_start, 3),
#             "end": round(inter_end - crop_start, 3),
#             "source_start": round(inter_start, 3),
#             "source_end": round(inter_end, 3),
#         })

#     return {
#         "audio_path": str(out_wav_path),
#         "duration": round(len(y_crop) / sr, 3),
#         "crop_start_original_audio": round(crop_start, 3),
#         "crop_end_original_audio": round(crop_end, 3),
#         "speech_timestamps_crop": speech_timestamps_crop,
#     }



# def build_wide_interval_crop(
#     y_full: np.ndarray,
#     sr: int,
#     crop_start_sec: float,
#     crop_end_sec: float,
#     speech_timestamps_sec,
#     out_wav_path: Path,
# ):
#     """
#     Build a continuous crop around a chosen interval.

#     Safer than tight VAD cropping:
#     - keeps context and soft speech around the selected segment
#     - avoids keeping the entire clip
#     """
#     audio_duration = len(y_full) / sr

#     crop_start = max(0.0, min(audio_duration, safe_float(crop_start_sec, 0.0)))
#     crop_end = max(0.0, min(audio_duration, safe_float(crop_end_sec, audio_duration)))

#     if crop_end <= crop_start:
#         return None

#     s = max(0, int(round(crop_start * sr)))
#     e = min(len(y_full), int(round(crop_end * sr)))

#     if e <= s:
#         return None

#     y_crop = y_full[s:e].astype(np.float32)
#     write_wav(out_wav_path, y_crop, sr)

#     speech_timestamps_crop = []
#     for seg in speech_timestamps_sec:
#         seg_start = safe_float(seg["start"], 0.0)
#         seg_end = safe_float(seg["end"], 0.0)

#         inter_start = max(seg_start, crop_start)
#         inter_end = min(seg_end, crop_end)

#         if inter_end <= inter_start:
#             continue

#         speech_timestamps_crop.append({
#             "start": round(inter_start - crop_start, 3),
#             "end": round(inter_end - crop_start, 3),
#             "source_start": round(inter_start, 3),
#             "source_end": round(inter_end, 3),
#         })

#     return {
#         "audio_path": str(out_wav_path),
#         "duration": round(len(y_crop) / sr, 3),
#         "crop_start_original_audio": round(crop_start, 3),
#         "crop_end_original_audio": round(crop_end, 3),
#         "speech_timestamps_crop": speech_timestamps_crop,
#     }


# def build_speech_only_rebuild(
#     y_full: np.ndarray,
#     sr: int,
#     speech_timestamps_sec,
#     out_wav_path: Path,
#     merge_gap_sec: float = 0.10,
#     silence_between_segments_sec: float = 0.08,
# ):
#     if len(speech_timestamps_sec) == 0:
#         return None

#     intervals = merge_intervals(speech_timestamps_sec, gap_sec=merge_gap_sec)
#     silence = np.zeros(int(round(silence_between_segments_sec * sr)), dtype=np.float32)

#     chunks = []
#     final_timestamps = []
#     cursor = 0.0

#     for seg in intervals:
#         s = max(0, int(round(seg["start"] * sr)))
#         e = min(len(y_full), int(round(seg["end"] * sr)))
#         if e <= s:
#             continue

#         chunk = y_full[s:e].astype(np.float32)
#         chunk_dur = len(chunk) / sr

#         if chunks and len(silence) > 0:
#             chunks.append(silence)
#             cursor += len(silence) / sr

#         start_final = cursor
#         end_final = cursor + chunk_dur

#         final_timestamps.append({
#             "start": round(start_final, 3),
#             "end": round(end_final, 3),
#             "source_start": round(seg["start"], 3),
#             "source_end": round(seg["end"], 3),
#         })

#         chunks.append(chunk)
#         cursor = end_final

#     if not chunks:
#         return None

#     y_final = np.concatenate(chunks, axis=0)
#     write_wav(out_wav_path, y_final, sr)

#     return {
#         "audio_path": str(out_wav_path),
#         "duration": round(len(y_final) / sr, 3),
#         "speech_timestamps_rebuilt": final_timestamps,
#         "source_intervals": intervals,
#     }


# # ============================================================
# # Whisper ASR
# # ============================================================

# def load_whisper_asr(model_name: str = "large-v3", device: str | None = None):
#     import whisper

#     if device is None:
#         device = "cuda" if torch.cuda.is_available() else "cpu"

#     return whisper.load_model(model_name, device=device)


# def transcribe_audio_whisper(
#     wav_path: Path,
#     whisper_model,
#     language: str | None = None,
# ):
#     """
#     Transcribe with Whisper.

#     If language=None, Whisper auto-detects the spoken language.
#     This is important for DFEW/MAFW because the speech is not always English.
#     """
#     if whisper_model is None:
#         return "", {}

#     try:
#         kwargs = {
#             "fp16": torch.cuda.is_available(),
#             "verbose": False,
#             "task": "transcribe",
#         }

#         if language is not None:
#             kwargs["language"] = language

#         result = whisper_model.transcribe(
#             str(wav_path),
#             **kwargs,
#         )

#         text = result.get("text", "")
#         return text.strip(), result

#     except Exception as ex:
#         print(f"[WARN] Whisper failed on {wav_path}: {ex}")
#         return "", {}



# def select_main_whisper_segment_text(
#     whisper_result: dict,
#     min_segment_duration_sec: float = 0.35,
#     min_segment_tokens: int = 2,
# ):
#     """
#     Select a stronger speech reference from Whisper segments.

#     Motivation:
#     In DFEW/MAFW, a short extra utterance can appear at the beginning.
#     If we use the whole transcript or the first recognized phrase blindly,
#     a tiny early utterance may dominate. This function picks the longest
#     reasonable Whisper segment as a safer "main utterance" reference.
#     """
#     if not isinstance(whisper_result, dict):
#         return {
#             "main_text": "",
#             "main_start": None,
#             "main_end": None,
#             "main_duration": 0.0,
#             "selection_reason": "missing_whisper_result",
#         }

#     segments = whisper_result.get("segments", [])
#     if not isinstance(segments, list) or len(segments) == 0:
#         return {
#             "main_text": str(whisper_result.get("text", "")).strip(),
#             "main_start": None,
#             "main_end": None,
#             "main_duration": 0.0,
#             "selection_reason": "fallback_full_whisper_text_no_segments",
#         }

#     candidates = []
#     for seg in segments:
#         text = str(seg.get("text", "")).strip()
#         start = safe_float(seg.get("start"), 0.0)
#         end = safe_float(seg.get("end"), start)
#         duration = max(0.0, end - start)
#         tokens = tokenize_text(text)

#         if not text:
#             continue

#         if duration < min_segment_duration_sec and len(tokens) < min_segment_tokens:
#             continue

#         candidates.append({
#             "text": text,
#             "start": round(start, 3),
#             "end": round(end, 3),
#             "duration": round(duration, 3),
#             "num_tokens": len(tokens),
#         })

#     if not candidates:
#         return {
#             "main_text": str(whisper_result.get("text", "")).strip(),
#             "main_start": None,
#             "main_end": None,
#             "main_duration": 0.0,
#             "selection_reason": "fallback_full_whisper_text_no_valid_segments",
#         }

#     # Prefer longer segment; token count breaks ties.
#     best = sorted(
#         candidates,
#         key=lambda x: (x["duration"], x["num_tokens"]),
#         reverse=True,
#     )[0]

#     return {
#         "main_text": best["text"],
#         "main_start": best["start"],
#         "main_end": best["end"],
#         "main_duration": best["duration"],
#         "num_tokens": best["num_tokens"],
#         "selection_reason": "longest_reasonable_whisper_segment",
#         "candidate_segments": candidates,
#     }

# # ============================================================
# # Parselmouth acoustic features
# # ============================================================

# def summarize_level(value, low_thr, high_thr, low_text, mid_text, high_text):
#     if value < low_thr:
#         return low_text
#     if value > high_thr:
#         return high_text
#     return mid_text


# def extract_parselmouth_features(
#     wav_path: Path,
#     pitch_floor: float = 75.0,
#     pitch_ceiling: float = 500.0,
# ):
#     snd = parselmouth.Sound(str(wav_path))
#     duration = safe_float(snd.get_total_duration(), 0.0)

#     pitch = snd.to_pitch(
#         pitch_floor=pitch_floor,
#         pitch_ceiling=pitch_ceiling,
#     )
#     pitch_values = pitch.selected_array["frequency"]
#     pitch_values = pitch_values[pitch_values > 0]

#     if len(pitch_values) > 0:
#         pitch_mean = safe_float(np.mean(pitch_values), 0.0)
#         pitch_std = safe_float(np.std(pitch_values), 0.0)
#         pitch_min = safe_float(np.min(pitch_values), 0.0)
#         pitch_max = safe_float(np.max(pitch_values), 0.0)
#         pitch_range = pitch_max - pitch_min
#         voiced_ratio = len(pitch_values) / max(1, len(pitch.selected_array["frequency"]))
#     else:
#         pitch_mean = pitch_std = pitch_min = pitch_max = pitch_range = 0.0
#         voiced_ratio = 0.0

#     intensity_obj = snd.to_intensity()
#     intensity_values = intensity_obj.values[0]
#     intensity_values = intensity_values[np.isfinite(intensity_values)]

#     if len(intensity_values) > 0:
#         intensity_mean = safe_float(np.mean(intensity_values), 0.0)
#         intensity_std = safe_float(np.std(intensity_values), 0.0)
#         intensity_min = safe_float(np.min(intensity_values), 0.0)
#         intensity_max = safe_float(np.max(intensity_values), 0.0)
#         intensity_range = intensity_max - intensity_min
#     else:
#         intensity_mean = intensity_std = intensity_min = intensity_max = intensity_range = 0.0

#     try:
#         point_process = parselmouth.praat.call(
#             snd, "To PointProcess (periodic, cc)", pitch_floor, pitch_ceiling
#         )
#         jitter_local = safe_float(
#             parselmouth.praat.call(
#                 point_process,
#                 "Get jitter (local)",
#                 0, 0, pitch_floor, pitch_ceiling, 1.3
#             ),
#             0.0,
#         )
#         shimmer_local = safe_float(
#             parselmouth.praat.call(
#                 [snd, point_process],
#                 "Get shimmer (local)",
#                 0, 0, pitch_floor, pitch_ceiling, 1.3, 1.6
#             ),
#             0.0,
#         )
#     except Exception:
#         jitter_local = 0.0
#         shimmer_local = 0.0

#     try:
#         harmonicity = snd.to_harmonicity_cc()
#         hnr_mean = safe_float(parselmouth.praat.call(harmonicity, "Get mean", 0, 0), 0.0)
#     except Exception:
#         hnr_mean = 0.0

#     features = {
#         "duration_sec": round(duration, 3),

#         "pitch_mean_hz": round(pitch_mean, 3),
#         "pitch_std_hz": round(pitch_std, 3),
#         "pitch_min_hz": round(pitch_min, 3),
#         "pitch_max_hz": round(pitch_max, 3),
#         "pitch_range_hz": round(pitch_range, 3),
#         "voiced_ratio": round(voiced_ratio, 4),

#         "intensity_mean_db": round(intensity_mean, 3),
#         "intensity_std_db": round(intensity_std, 3),
#         "intensity_min_db": round(intensity_min, 3),
#         "intensity_max_db": round(intensity_max, 3),
#         "intensity_range_db": round(intensity_range, 3),

#         "jitter_local": round(jitter_local, 6),
#         "shimmer_local": round(shimmer_local, 6),
#         "hnr_mean_db": round(hnr_mean, 3),
#     }

#     summary_parts = []

#     if pitch_mean > 0:
#         summary_parts.append(
#             f"average pitch {pitch_mean:.1f} Hz, pitch variation {pitch_std:.1f} Hz, range {pitch_range:.1f} Hz"
#         )
#         summary_parts.append(
#             summarize_level(
#                 pitch_range,
#                 40.0,
#                 120.0,
#                 "relatively narrow pitch range",
#                 "moderate pitch variation",
#                 "wide pitch variation",
#             )
#         )
#     else:
#         summary_parts.append("pitch could not be reliably estimated")

#     if intensity_mean > 0:
#         summary_parts.append(
#             f"average intensity {intensity_mean:.1f} dB, intensity variation {intensity_std:.1f} dB"
#         )
#         summary_parts.append(
#             summarize_level(
#                 intensity_range,
#                 8.0,
#                 20.0,
#                 "fairly steady loudness",
#                 "moderate loudness variation",
#                 "strong loudness variation",
#             )
#         )
#     else:
#         summary_parts.append("intensity could not be reliably estimated")

#     summary_parts.append(
#         summarize_level(
#             jitter_local,
#             0.01,
#             0.03,
#             "stable phonation",
#             "some irregular pitch perturbation",
#             "high pitch perturbation",
#         )
#     )

#     summary_parts.append(
#         summarize_level(
#             shimmer_local,
#             0.03,
#             0.08,
#             "stable amplitude",
#             "some amplitude instability",
#             "high amplitude instability",
#         )
#     )

#     summary_parts.append(
#         summarize_level(
#             hnr_mean,
#             10.0,
#             20.0,
#             "rather noisy or breathy voice quality",
#             "moderately clear voice quality",
#             "clear harmonic voice quality",
#         )
#     )

#     acoustic_summary = "; ".join(summary_parts)
#     return features, acoustic_summary


# # ============================================================
# # Flamingo speech and tone extraction
# # ============================================================


# def extract_quoted_spans(text: str):
#     """
#     Extract likely speech spans enclosed in quotation marks from Flamingo output.

#     Flamingo often mentions the spoken utterance inside the thinking trace or
#     final answer between quotes. These quoted spans are used only for
#     Whisper-Flamingo agreement, not as the final transcript source.

#     Supported quote styles:
#     - double quotes: "..."
#     - single quotes: '...'
#     - curly double quotes: “...”
#     - curly single quotes: ‘...’
#     """
#     text = str(text or "")

#     quote_patterns = [
#         r'"([^"\n]+)"',
#         r"'([^'\n]+)'",
#         r"“([^”\n]+)”",
#         r"‘([^’\n]+)’",
#     ]

#     spans = []
#     for pattern in quote_patterns:
#         for m in re.finditer(pattern, text):
#             quoted_text = m.group(1).strip()
#             if not quoted_text:
#                 continue

#             spans.append({
#                 "text": quoted_text,
#                 "start_char": m.start(),
#                 "end_char": m.end(),
#                 "quote_type": m.group(0)[0],
#             })

#     # Remove exact/normalized duplicates while preserving order.
#     unique_spans = []
#     seen = set()
#     for span in sorted(spans, key=lambda x: x["start_char"]):
#         key = normalize_text(span["text"])
#         if not key or key in seen:
#             continue
#         seen.add(key)
#         unique_spans.append(span)

#     return unique_spans


# def build_flamingo_speech_for_agreement(
#     flamingo_raw: str,
#     speech_flamingo: str,
# ):
#     """
#     Build the Flamingo-side speech string used for agreement with Whisper.

#     Policy:
#     - Prefer quoted speech extracted from Flamingo raw output.
#     - If no quoted speech exists, fall back to the parsed Flamingo [Speech] field.
#     - This text is only used for agreement checking.
#     - The final transcript still comes from Whisper only.
#     """
#     quoted_spans = extract_quoted_spans(flamingo_raw)

#     if quoted_spans:
#         quoted_text = " ".join(span["text"] for span in quoted_spans).strip()
#         return {
#             "flamingo_speech_for_agreement": quoted_text,
#             "flamingo_speech_for_agreement_source": "quoted_speech_from_flamingo_raw",
#             "has_flamingo_quoted_speech": True,
#             "flamingo_quoted_speech_spans": quoted_spans,
#         }

#     fallback_text = str(speech_flamingo or "").strip()
#     return {
#         "flamingo_speech_for_agreement": fallback_text,
#         "flamingo_speech_for_agreement_source": "parsed_flamingo_speech_fallback",
#         "has_flamingo_quoted_speech": False,
#         "flamingo_quoted_speech_spans": [],
#     }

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


# def clean_model_output(text: str) -> str:
#     text = str(text).strip()

#     text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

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


# def strip_timestamps(text: str) -> str:
#     text = re.sub(
#         r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
#         "",
#         text,
#         flags=re.IGNORECASE,
#     )
#     text = re.sub(r"<\|[\d.]+\|>s?", "", text)
#     return text.strip(" .,\n\t")


# def extract_speech_and_tone(text: str):
#     text = clean_model_output(text)

#     speech = ""
#     tone = ""

#     speech_match = re.search(
#         r"\[speech\]\s*:?\s*(.*?)(?=\[tone\]\s*:?|$)",
#         text,
#         flags=re.IGNORECASE | re.DOTALL,
#     )

#     tone_match = re.search(
#         r"\[tone\]\s*:?\s*(.*)",
#         text,
#         flags=re.IGNORECASE | re.DOTALL,
#     )

#     if speech_match:
#         speech = speech_match.group(1).strip(" .,\n\t")

#     if tone_match:
#         tone = tone_match.group(1).strip(" .,\n\t")

#     speech = strip_timestamps(speech)
#     tone = strip_timestamps(tone)

#     if not speech:
#         speech = "unclear speech"

#     if not tone:
#         tone = "unclear vocal tone"

#     return speech, tone


# @torch.inference_mode()
# def generate_flamingo_speech_and_tone(
#     audio_path: Path,
#     model,
#     processor,
#     max_new_tokens: int = 1024,
# ):
#     prompt = (
#         "Reason step by step with timestamps before answering. "
#         "Listen to the main foreground speaker's speech, extract the speech transcript, vocal tone and delivery. "
#         "If there are multiple speakers or overlapping voices, say so in the tone or speech field. "
#         "Do not infer the emotion label. "
#         "For [Tone], mention pitch, loudness, speaking rate, pauses, tension, laughter, "
#         "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
#         "If speech is not clear, say [Speech]: unclear speech. "
#         "If there is no clear tone, say [Tone]: unclear vocal tone. "
#         "Final answer after thinking must be exactly in this format: "
#         "[Speech]: transcript, [Tone]: description."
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

#     speech, tone = extract_speech_and_tone(output)
#     return speech, tone, output


# # ============================================================
# # Qwen LLM extraction and validation
# # ============================================================

# def load_text_llm(
#     model_id: str = "Qwen/Qwen2.5-14B-Instruct",
#     dtype=torch.bfloat16,
# ):
#     tokenizer = AutoTokenizer.from_pretrained(model_id)

#     model_llm = AutoModelForCausalLM.from_pretrained(
#         model_id,
#         torch_dtype=dtype,
#         device_map="cuda" if torch.cuda.is_available() else "auto",
#     ).eval()

#     return model_llm, tokenizer


# @torch.inference_mode()
# def extract_speech_and_tone_with_llm(
#     text: str,
#     acoustic_summary: str,
#     acoustic_features: dict,
#     whisper_asr_text: str,
#     flamingo_speech: str,
#     primary_speech_reference: str,
#     primary_speech_source: str,
#     model_llm,
#     tokenizer,
#     max_new_tokens: int = 180,
# ):
#     """
#     Qwen final tone cleaner.

#     Important design:
#     - Qwen does not hear the audio.
#     - Whisper is always the speech source.
#     - Qwen must not replace the speech transcript with Flamingo speech.
#     - Flamingo + Parselmouth are mainly used for tone.
#     """
#     prompt = f"""
# You are a careful vocal-tone cleaner.

# Important:
# You do not hear the audio directly. You only see transcripts/descriptions.
# Therefore, do not invent or replace speech content.

# Speech rules:
# - Use the Whisper transcript exactly as the speech content.
# - Do not use Flamingo speech to replace the transcript.
# - Do not translate the transcript.
# - The speech may be non-English. Preserve the original language.
# - Output [Speech] using exactly the Whisper transcript provided below.

# Tone rules:
# - Use Flamingo and acoustic features to describe vocal delivery.
# - Do not infer emotion labels.
# - Mention multiple speakers or overlapping voices only if the evidence says so.
# - Use acoustic features only to support tone, not to invent speech.

# Output exactly:
# [Speech]: transcript, [Tone]: description.

# Whisper transcript to preserve:
# {primary_speech_reference}

# Whisper ASR transcript:
# {whisper_asr_text}

# Flamingo extracted speech:
# {flamingo_speech}

# Raw Flamingo output:
# {text}

# Acoustic summary:
# {acoustic_summary}

# Acoustic features:
# {json.dumps(acoustic_features, ensure_ascii=False)}

# Output:
# """

#     messages = [{"role": "user", "content": prompt}]

#     formatted_prompt = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True,
#     )

#     inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model_llm.device)

#     output = model_llm.generate(
#         **inputs,
#         max_new_tokens=max_new_tokens,
#         do_sample=False,
#     )

#     completion = output[:, inputs["input_ids"].shape[1]:]
#     decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

#     _speech, tone = extract_speech_and_tone(decoded)

#     # Enforce Whisper-only speech even if Qwen tries to alter it.
#     speech = str(primary_speech_reference or "").strip()
#     if not speech:
#         speech = "unclear speech"

#     return speech, tone, decoded

# def extract_json_object(text: str):
#     text = str(text).strip()
#     text = re.sub(r"```json\s*", "", text, flags=re.IGNORECASE)
#     text = re.sub(r"```\s*", "", text)

#     m = re.search(r"\{.*\}", text, flags=re.DOTALL)
#     if not m:
#         return None

#     try:
#         return json.loads(m.group(0))
#     except Exception:
#         return None


# @torch.inference_mode()
# def validate_sample_with_llm(
#     dataset_name: str,
#     emotion: str,
#     whisper_asr_text: str,
#     flamingo_speech: str,
#     flamingo_tone: str,
#     flamingo_raw: str,
#     final_speech: str,
#     final_tone: str,
#     speech_stats: dict,
#     acoustic_summary: str,
#     acoustic_features: dict,
#     model_llm,
#     tokenizer,
#     max_new_tokens: int = 256,
# ):
#     prompt = f"""
# You are validating an automatically processed audio sample from an emotion dataset.

# The dataset has an emotion label, but no gold transcript.
# Your job is not to force the speech/tone to match the emotion label.
# Your job is to decide whether the sample is usable for training a model to output speech, vocal tone, and emotion.

# Decide:
# - speech_quality: clear | partial | unclear
# - speaker_status: single_speaker | multiple_speakers | uncertain
# - tone_status: supported | weak | unsupported
# - keep_status: keep | flag | skip
# - reason: short explanation

# Guidelines:
# - keep: clear or reasonably partial speech, one main speaker, tone supported.
# - flag: usable but imperfect, such as partial speech, some background noise, weak tone.
# - skip: mostly unclear speech, strong multiple-speaker overlap, no speech, music/noise/laughter only, or unsupported hallucinated transcript.
# - Do not reject just because the vocal tone does not obviously match the emotion label.

# Dataset: {dataset_name}
# Emotion label: {emotion}

# Whisper ASR transcript:
# {whisper_asr_text}

# Note:
# The transcript may be non-English. Do not mark it invalid only because it is not English.

# Final extracted speech:
# {final_speech}

# Important:
# The final speech should usually follow Whisper when Whisper is non-empty and not obviously bad. Flamingo speech is auxiliary evidence, not the main transcript source.
# If Whisper and Flamingo speech had substantial disagreement, the sample should already have been skipped before validation.

# Final extracted tone:
# {final_tone}

# Flamingo extracted speech:
# {flamingo_speech}

# Flamingo extracted tone:
# {flamingo_tone}

# Flamingo raw:
# {flamingo_raw}

# VAD and energy stats:
# {json.dumps(speech_stats, ensure_ascii=False)}

# Acoustic summary:
# {acoustic_summary}

# Acoustic features:
# {json.dumps(acoustic_features, ensure_ascii=False)}

# Output only valid JSON with this schema:
# {{
#   "speech_quality": "clear|partial|unclear",
#   "speaker_status": "single_speaker|multiple_speakers|uncertain",
#   "tone_status": "supported|weak|unsupported",
#   "keep_status": "keep|flag|skip",
#   "reason": "short reason"
# }}
# """

#     messages = [{"role": "user", "content": prompt}]

#     formatted_prompt = tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=True,
#     )

#     inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model_llm.device)

#     output = model_llm.generate(
#         **inputs,
#         max_new_tokens=max_new_tokens,
#         do_sample=False,
#     )

#     completion = output[:, inputs["input_ids"].shape[1]:]
#     decoded = tokenizer.decode(completion[0], skip_special_tokens=True)

#     parsed = extract_json_object(decoded)
#     if parsed is None:
#         parsed = {
#             "speech_quality": "unclear",
#             "speaker_status": "uncertain",
#             "tone_status": "weak",
#             "keep_status": "flag",
#             "reason": "validator_json_parse_failed",
#             "raw_validator_output": decoded,
#         }

#     return parsed, decoded


# def heuristic_validate_sample(
#     whisper_asr_text: str,
#     final_speech: str,
#     final_tone: str,
#     speech_stats: dict,
# ):
#     speech_tokens = tokenize_text(whisper_asr_text)
#     final_tokens = tokenize_text(final_speech)

#     suspicious_patterns = [
#         "multiple speaker",
#         "multiple speakers",
#         "overlapping",
#         "overlap",
#         "background voice",
#         "another voice",
#         "second speaker",
#         "two speakers",
#         "unclear speech",
#         "no clear speech",
#     ]

#     combined = f"{final_speech} {final_tone}".lower()

#     if speech_stats.get("total_speech_duration", 0.0) < 0.6:
#         return {
#             "speech_quality": "unclear",
#             "speaker_status": "uncertain",
#             "tone_status": "weak",
#             "keep_status": "skip",
#             "reason": "too_little_speech",
#         }

#     if any(p in combined for p in suspicious_patterns):
#         return {
#             "speech_quality": "partial",
#             "speaker_status": "multiple_speakers",
#             "tone_status": "weak",
#             "keep_status": "flag",
#             "reason": "possible_multiple_speakers_or_unclear_speech",
#         }

#     if len(speech_tokens) == 0 and len(final_tokens) <= 2:
#         return {
#             "speech_quality": "unclear",
#             "speaker_status": "uncertain",
#             "tone_status": "weak",
#             "keep_status": "flag",
#             "reason": "weak_or_missing_transcript",
#         }

#     return {
#         "speech_quality": "partial" if len(speech_tokens) <= 2 else "clear",
#         "speaker_status": "single_speaker",
#         "tone_status": "supported" if final_tone and final_tone != "unclear vocal tone" else "weak",
#         "keep_status": "keep",
#         "reason": "passed_heuristic_validation",
#     }


# # ============================================================
# # Annotation loading
# # ============================================================

# def load_annotations(annotation_path: Path):
#     """
#     Robust annotation loader.

#     Supports:
#     1. MAFW-style TXT rows:
#        03747.mp4 anger

#     2. CSV with headers:
#        video,emotion
#        video,label
#        file,category

#     3. CSV without headers:
#        03747.mp4,anger

#     4. Whitespace-separated non-TXT files when needed.
#     """
#     suffix = annotation_path.suffix.lower()

#     if suffix == ".txt":
#         df = pd.read_csv(
#             annotation_path,
#             sep=r"\s+",
#             header=None,
#             names=["video", "emotion"],
#             engine="python",
#         )
#         df.columns = [str(c).strip() for c in df.columns]
#         return df

#     # First try a normal headered CSV.
#     df = pd.read_csv(annotation_path)
#     df.columns = [str(c).strip() for c in df.columns]

#     lower_cols = {str(c).strip().lower() for c in df.columns}
#     known_cols = {
#         "video", "video_name", "file", "file_name", "path", "clip", "clip_name",
#         "id", "video_id", "clip_id", "name",
#         "emotion", "label", "expression", "category", "single_label", "compound_label",
#         "text", "caption", "description", "utterance", "transcript",
#     }

#     has_known_col = len(lower_cols.intersection(known_cols)) > 0

#     # If no recognizable headers, retry as headerless CSV.
#     if not has_known_col:
#         try:
#             df_no_header = pd.read_csv(annotation_path, header=None)
#             if df_no_header.shape[1] >= 2:
#                 df_no_header = df_no_header.iloc[:, :2]
#                 df_no_header.columns = ["video", "emotion"]
#                 return df_no_header
#         except Exception:
#             pass

#         # Last fallback: whitespace separated headerless.
#         try:
#             df_ws = pd.read_csv(
#                 annotation_path,
#                 sep=r"\s+",
#                 header=None,
#                 names=["video", "emotion"],
#                 engine="python",
#             )
#             if df_ws.shape[1] >= 2:
#                 df_ws = df_ws.iloc[:, :2]
#                 df_ws.columns = ["video", "emotion"]
#                 return df_ws
#         except Exception:
#             pass

#     return df


# # ============================================================
# # Target formatting
# # ============================================================

# def build_target_text(event):
#     tone = str(event.get("tone", "")).strip()
#     tone = re.sub(r"^\[tone\]\s*:?", "", tone, flags=re.IGNORECASE).strip()
#     if not tone:
#         tone = "unclear vocal tone"

#     speech_text = str(event.get("utterance", "")).strip()
#     if not speech_text:
#         speech_text = str(event.get("speech", "")).strip()
#     if not speech_text:
#         speech_text = "unclear speech"

#     text = f'[speech] <{event["speaker"]}>: "{speech_text}"'

#     text += (
#         f' from <|{event["start"]:.2f}|>s to <|{event["end"]:.2f}|>s, '
#         f'[tone] {tone}'
#     )

#     if event.get("emotion") is not None:
#         text += f', [emotion] {event["emotion"]}'

#     text += "."
#     return text



# # ============================================================
# # Memory cleanup
# # ============================================================

# def cleanup_torch_models(*objs):
#     """
#     Delete large model objects and clear CUDA cache before loading the next model.

#     Use this between:
#         1. Whisper + Flamingo pass
#         2. Qwen final pass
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


# # ============================================================
# # Pass 1: VAD + Whisper + Flamingo + acoustic features
# # ============================================================

# def build_dfew_mafw_intermediate_pass(
#     dataset_name: str,
#     annotation_csv: Path,
#     video_root: Path,
#     output_root: Path,
#     split: str = "train",
#     sr: int = 16000,

#     video_column_candidates=(
#         "video",
#         "video_name",
#         "file",
#         "file_name",
#         "path",
#         "clip",
#         "clip_name",
#         "Video",
#         "Video_Name",
#         "File",
#         "File_Name",
#         "Path",
#         "Clip",
#         "Clip_Name",
#     ),
#     id_column_candidates=(
#         "id",
#         "video_id",
#         "clip_id",
#         "name",
#         "video_name",
#         "ID",
#         "Video_ID",
#         "Clip_ID",
#         "Name",
#         "Video_Name",
#     ),
#     text_column_candidates=(
#         "text",
#         "caption",
#         "description",
#         "utterance",
#         "transcript",
#         "english_description",
#         "description_en",
#     ),
#     emotion_column_candidates=(
#         "emotion",
#         "label",
#         "expression",
#         "category",
#         "single_label",
#         "compound_label",
#         "Emotion",
#         "Label",
#         "Expression",
#         "Category",
#         "emotion_label",
#         "Emotion_Label",
#     ),

#     max_samples: int | None = None,

#     # VAD
#     vad_threshold: float = 0.30,
#     min_speech_duration_ms: int = 150,
#     min_silence_duration_ms: int = 300,
#     speech_pad_ms: int = 80,

#     # Main audio selection
#     # "full_audio" is safest for DFEW/MAFW because VAD may remove soft/emotional speech.
#     # The VAD continuous crop is still saved as an audit file.
#     # Other option: "vad_continuous_crop".
#     main_audio_mode: str = "wide_whisper_segment_crop",

#     # Cropping
#     continuous_left_pad_sec: float = 0.05,
#     continuous_right_pad_sec: float = 0.08,

#     # Wide crop modes:
#     # - wide_whisper_segment_crop: crop around the longest reasonable Whisper segment.
#     # - wide_vad_crop: crop around first-to-last VAD speech with larger padding.
#     # - full_audio: keep full extracted audio.
#     # - vad_continuous_crop: use tight VAD crop.
#     wide_crop_left_pad_sec: float = 0.50,
#     wide_crop_right_pad_sec: float = 0.50,
#     whisper_segment_crop_left_pad_sec: float = 0.30,
#     whisper_segment_crop_right_pad_sec: float = 0.50,
#     fallback_to_wide_vad_crop: bool = False,

#     build_speech_only_audit_audio: bool = True,
#     speech_only_merge_gap_sec: float = 0.10,
#     speech_only_silence_between_segments_sec: float = 0.08,

#     # Filtering
#     enable_speech_filtering: bool = True,
#     min_clip_duration_sec: float = 0.7,
#     min_total_speech_sec: float = 0.6,
#     min_longest_segment_sec: float = 0.35,
#     min_speech_ratio: float = 0.05,
#     max_speech_ratio: float | None = None,
#     min_speech_rms_db: float = -48.0,
#     min_speech_peak_db: float = -38.0,

#     # Whisper
#     use_whisper: bool = True,
#     whisper_model_name: str = "large-v3",

#     # Main Whisper segment reference.
#     # Useful when a tiny extra utterance appears at the beginning.
#     use_main_whisper_segment_reference: bool = True,
#     min_main_whisper_segment_duration_sec: float = 0.35,
#     min_main_whisper_segment_tokens: int = 2,

#     # Flamingo
#     use_flamingo: bool = True,
#     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

#     overwrite_audio: bool = False,
# ):
#     """
#     First pass:
#     - extracts audio
#     - runs VAD
#     - builds continuous crop as the main audio
#     - optionally builds speech-only audit audio
#     - runs Whisper
#     - extracts Parselmouth features
#     - runs Flamingo
#     - writes intermediate JSONL

#     No Qwen model is loaded in this pass.
#     """
#     output_root.mkdir(parents=True, exist_ok=True)

#     output_audio_dir = output_root / "audio"
#     output_continuous_dir = output_root / "continuous_speech_crop"
#     output_speech_only_dir = output_root / "speech_only_audit"

#     intermediate_jsonl = output_root / f"{dataset_name.lower()}_{split}_intermediate_no_qwen.jsonl"
#     pass1_skipped_jsonl = output_root / f"{dataset_name.lower()}_{split}_pass1_skipped.jsonl"

#     output_audio_dir.mkdir(parents=True, exist_ok=True)
#     output_continuous_dir.mkdir(parents=True, exist_ok=True)
#     output_speech_only_dir.mkdir(parents=True, exist_ok=True)

#     df = load_annotations(annotation_csv)

#     print("Columns:", list(df.columns))
#     print("Number of rows:", len(df))

#     print("Loading Silero VAD...")
#     vad_model, get_speech_timestamps, read_audio = load_silero_vad()

#     if use_whisper:
#         print("Loading Whisper...")
#         whisper_model = load_whisper_asr(model_name=whisper_model_name)
#     else:
#         whisper_model = None

#     if use_flamingo:
#         print("Loading Flamingo...")
#         flamingo_model, flamingo_processor = load_flamingo_next(
#             model_id=flamingo_model_id,
#         )
#     else:
#         flamingo_model, flamingo_processor = None, None

#     n = len(df) if max_samples is None else min(max_samples, len(df))

#     written_count = 0
#     skipped_count = 0

#     with (
#         intermediate_jsonl.open("w", encoding="utf-8") as f_out,
#         pass1_skipped_jsonl.open("w", encoding="utf-8") as f_skip,
#     ):
#         for idx in range(n):
#             row = df.iloc[idx].to_dict()

#             video_name = safe_get(row, video_column_candidates, default=None)
#             if video_name is None:
#                 video_name = safe_get(
#                     row,
#                     id_column_candidates,
#                     default=f"sample_{idx}",
#                 )

#             video_path = find_video_path(video_root, str(video_name))
#             if video_path is None:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": str(video_name),
#                     "reason": "missing_video",
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Missing video for row {idx}: {video_name}")
#                 continue

#             sample_id_raw = safe_get(
#                 row,
#                 id_column_candidates,
#                 default=Path(video_path).stem,
#             )
#             sample_id = make_safe_id(sample_id_raw)

#             utterance = safe_get(row, text_column_candidates, default="")
#             utterance = "" if utterance is None else str(utterance).strip()

#             emotion = safe_get(row, emotion_column_candidates, default=None)
#             emotion = normalize_emotion_label(emotion, dataset_name)

#             wav_path = output_audio_dir / f"{sample_id}.wav"
#             continuous_wav_path = output_continuous_dir / f"{sample_id}_continuous.wav"
#             speech_only_wav_path = output_speech_only_dir / f"{sample_id}_speech_only.wav"

#             ok = extract_audio(
#                 video_path=video_path,
#                 wav_path=wav_path,
#                 sr=sr,
#                 overwrite=overwrite_audio,
#             )

#             if not ok:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "reason": "audio_extraction_failed",
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Audio extraction failed: {video_path}")
#                 continue

#             try:
#                 y_original, read_sr = load_wav_mono(wav_path)
#                 if read_sr != sr:
#                     raise ValueError(f"Expected {sr} Hz but found {read_sr}")
#             except Exception as ex:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "reason": "could_not_read_wav",
#                     "error": str(ex),
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Could not read wav {wav_path}: {ex}")
#                 continue

#             duration = len(y_original) / sr

#             if duration <= 0:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "reason": "empty_audio",
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Empty audio: {wav_path}")
#                 continue

#             speech_timestamps_original = get_speech_timestamps_silero(
#                 wav_path=wav_path,
#                 model=vad_model,
#                 get_speech_timestamps=get_speech_timestamps,
#                 read_audio=read_audio,
#                 sr=sr,
#                 threshold=vad_threshold,
#                 min_speech_duration_ms=min_speech_duration_ms,
#                 min_silence_duration_ms=min_silence_duration_ms,
#                 speech_pad_ms=speech_pad_ms,
#             )

#             if len(speech_timestamps_original) == 0:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "duration": round(duration, 3),
#                     "reason": "no_speech_detected",
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] No speech detected: {sample_id}")
#                 continue

#             y_speech_concat = build_speech_concat_array(
#                 y_full=y_original,
#                 sr=sr,
#                 speech_timestamps_sec=speech_timestamps_original,
#             )

#             keep, filter_reason, speech_stats = should_keep_audio(
#                 duration=duration,
#                 y_original=y_original,
#                 y_speech_concat=y_speech_concat,
#                 speech_timestamps_sec=speech_timestamps_original,
#                 min_clip_duration_sec=min_clip_duration_sec,
#                 min_total_speech_sec=min_total_speech_sec,
#                 min_longest_segment_sec=min_longest_segment_sec,
#                 min_speech_ratio=min_speech_ratio,
#                 max_speech_ratio=max_speech_ratio,
#                 min_speech_rms_db=min_speech_rms_db,
#                 min_speech_peak_db=min_speech_peak_db,
#             )

#             if enable_speech_filtering and not keep:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "duration": round(duration, 3),
#                     "reason": filter_reason,
#                     "speech_stats": speech_stats,
#                     "speech_timestamps_original": speech_timestamps_original,
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] {sample_id}: {filter_reason} | {speech_stats}")
#                 continue

#             continuous_build = build_continuous_speech_crop(
#                 y_full=y_original,
#                 sr=sr,
#                 speech_timestamps_sec=speech_timestamps_original,
#                 out_wav_path=continuous_wav_path,
#                 left_pad_sec=continuous_left_pad_sec,
#                 right_pad_sec=continuous_right_pad_sec,
#             )

#             if continuous_build is None:
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "reason": "continuous_crop_failed",
#                     "speech_stats": speech_stats,
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Continuous crop failed: {sample_id}")
#                 continue

#             if build_speech_only_audit_audio:
#                 speech_only_build = build_speech_only_rebuild(
#                     y_full=y_original,
#                     sr=sr,
#                     speech_timestamps_sec=speech_timestamps_original,
#                     out_wav_path=speech_only_wav_path,
#                     merge_gap_sec=speech_only_merge_gap_sec,
#                     silence_between_segments_sec=speech_only_silence_between_segments_sec,
#                 )
#             else:
#                 speech_only_build = None

#             # ------------------------------------------------------------
#             # Main audio policy
#             # ------------------------------------------------------------
#             # First run Whisper on the full extracted audio. This lets us select
#             # the main utterance using Whisper segments before deciding the final
#             # crop. This avoids the failure mode where a tiny early utterance is
#             # kept while the main utterance is removed by VAD.
#             whisper_asr_text_full = ""
#             whisper_raw_full = {}
#             whisper_main_segment = {
#                 "main_text": "",
#                 "main_start": None,
#                 "main_end": None,
#                 "main_duration": 0.0,
#                 "selection_reason": "whisper_disabled",
#             }

#             if use_whisper:
#                 whisper_asr_text_full, whisper_raw_full = transcribe_audio_whisper(
#                     wav_path=wav_path,
#                     whisper_model=whisper_model,
#                     language=None,
#                 )

#                 if use_main_whisper_segment_reference:
#                     whisper_main_segment = select_main_whisper_segment_text(
#                         whisper_result=whisper_raw_full,
#                         min_segment_duration_sec=min_main_whisper_segment_duration_sec,
#                         min_segment_tokens=min_main_whisper_segment_tokens,
#                     )

#             wide_vad_wav_path = output_continuous_dir / f"{sample_id}_wide_vad.wav"
#             wide_whisper_wav_path = output_continuous_dir / f"{sample_id}_wide_whisper.wav"

#             wide_vad_build = build_wide_interval_crop(
#                 y_full=y_original,
#                 sr=sr,
#                 crop_start_sec=speech_timestamps_original[0]["start"] - wide_crop_left_pad_sec,
#                 crop_end_sec=speech_timestamps_original[-1]["end"] + wide_crop_right_pad_sec,
#                 speech_timestamps_sec=speech_timestamps_original,
#                 out_wav_path=wide_vad_wav_path,
#             )

#             wide_whisper_build = None
#             if (
#                 whisper_main_segment.get("main_start") is not None
#                 and whisper_main_segment.get("main_end") is not None
#                 and safe_float(whisper_main_segment.get("main_end")) > safe_float(whisper_main_segment.get("main_start"))
#             ):
#                 wide_whisper_build = build_wide_interval_crop(
#                     y_full=y_original,
#                     sr=sr,
#                     crop_start_sec=safe_float(whisper_main_segment["main_start"]) - whisper_segment_crop_left_pad_sec,
#                     crop_end_sec=safe_float(whisper_main_segment["main_end"]) + whisper_segment_crop_right_pad_sec,
#                     speech_timestamps_sec=speech_timestamps_original,
#                     out_wav_path=wide_whisper_wav_path,
#                 )

#             if main_audio_mode == "wide_whisper_segment_crop":
#                 if wide_whisper_build is not None:
#                     chosen_build = wide_whisper_build
#                     main_audio_selection_reason = "wide_crop_around_longest_reasonable_whisper_segment"
#                 elif fallback_to_wide_vad_crop and wide_vad_build is not None:
#                     chosen_build = wide_vad_build
#                     main_audio_selection_reason = "fallback_wide_vad_crop_because_whisper_segment_missing"
#                 else:
#                     chosen_build = None
#                     main_audio_selection_reason = "failed_wide_whisper_segment_crop"

#                 if chosen_build is None:
#                     skipped_count += 1
#                     skip_record = {
#                         "index": idx,
#                         "id": sample_id,
#                         "source_video": str(video_path),
#                         "audio_path": str(wav_path),
#                         "reason": "main_audio_crop_failed",
#                         "main_audio_mode": main_audio_mode,
#                         "main_audio_selection_reason": main_audio_selection_reason,
#                         "whisper_main_segment": whisper_main_segment,
#                         "speech_stats": speech_stats,
#                         "metadata": row,
#                     }
#                     f_skip.write(json_dumps(skip_record) + "\n")
#                     print(f"[SKIP] Main audio crop failed: {sample_id}")
#                     continue

#                 final_audio_path = Path(chosen_build["audio_path"])
#                 final_audio_duration = chosen_build["duration"]
#                 final_speech_timestamps = chosen_build["speech_timestamps_crop"]
#                 final_crop_start_original_audio = chosen_build["crop_start_original_audio"]
#                 final_crop_end_original_audio = chosen_build["crop_end_original_audio"]

#             elif main_audio_mode == "wide_vad_crop":
#                 if wide_vad_build is None:
#                     skipped_count += 1
#                     skip_record = {
#                         "index": idx,
#                         "id": sample_id,
#                         "source_video": str(video_path),
#                         "audio_path": str(wav_path),
#                         "reason": "wide_vad_crop_failed",
#                         "speech_stats": speech_stats,
#                         "metadata": row,
#                     }
#                     f_skip.write(json_dumps(skip_record) + "\n")
#                     print(f"[SKIP] Wide VAD crop failed: {sample_id}")
#                     continue

#                 final_audio_path = Path(wide_vad_build["audio_path"])
#                 final_audio_duration = wide_vad_build["duration"]
#                 final_speech_timestamps = wide_vad_build["speech_timestamps_crop"]
#                 final_crop_start_original_audio = wide_vad_build["crop_start_original_audio"]
#                 final_crop_end_original_audio = wide_vad_build["crop_end_original_audio"]
#                 main_audio_selection_reason = "wide_crop_around_first_to_last_vad_speech"

#             elif main_audio_mode == "full_audio":
#                 final_audio_path = wav_path
#                 final_audio_duration = round(duration, 3)
#                 final_speech_timestamps = [
#                     {
#                         "start": seg["start"],
#                         "end": seg["end"],
#                         "source_start": seg["start"],
#                         "source_end": seg["end"],
#                     }
#                     for seg in speech_timestamps_original
#                 ]
#                 final_crop_start_original_audio = 0.0
#                 final_crop_end_original_audio = round(duration, 3)
#                 main_audio_selection_reason = "full_audio_preserves_all_speech_vad_used_for_filtering_only"

#             elif main_audio_mode == "vad_continuous_crop":
#                 final_audio_path = Path(continuous_build["audio_path"])
#                 final_audio_duration = continuous_build["duration"]
#                 final_speech_timestamps = continuous_build["speech_timestamps_crop"]
#                 final_crop_start_original_audio = continuous_build["crop_start_original_audio"]
#                 final_crop_end_original_audio = continuous_build["crop_end_original_audio"]
#                 main_audio_selection_reason = "tight_vad_continuous_crop"

#             else:
#                 raise ValueError(
#                     f"Unknown main_audio_mode={main_audio_mode}. "
#                     "Use 'wide_whisper_segment_crop', 'wide_vad_crop', "
#                     "'full_audio', or 'vad_continuous_crop'."
#                 )

#             # Re-run Whisper on the chosen final audio crop so the transcript
#             # matches the actual training audio. If final audio is full audio,
#             # reuse the full-audio result.
#             if use_whisper and str(final_audio_path) == str(wav_path):
#                 whisper_asr_text = whisper_asr_text_full
#                 whisper_raw = whisper_raw_full
#             elif use_whisper:
#                 whisper_asr_text, whisper_raw = transcribe_audio_whisper(
#                     wav_path=final_audio_path,
#                     whisper_model=whisper_model,
#                     language=None,
#                 )
#             else:
#                 whisper_asr_text = ""
#                 whisper_raw = {}

#             whisper_language = whisper_raw.get("language") if isinstance(whisper_raw, dict) else None

#             if use_whisper and looks_like_bad_transcript(whisper_asr_text):
#                 skipped_count += 1
#                 skip_record = {
#                     "index": idx,
#                     "id": sample_id,
#                     "source_video": str(video_path),
#                     "audio_path": str(wav_path),
#                     "selected_audio_path": str(final_audio_path),
#                     "reason": "empty_or_invalid_whisper_asr",
#                     "whisper_asr_text": whisper_asr_text,
#                     "whisper_language": whisper_language,
#                     "main_audio_mode": main_audio_mode,
#                     "main_audio_selection_reason": main_audio_selection_reason,
#                     "whisper_main_segment": whisper_main_segment,
#                     "speech_stats": speech_stats,
#                     "metadata": row,
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Empty/invalid Whisper ASR: {sample_id}")
#                 continue

#             try:
#                 acoustic_features, acoustic_summary = extract_parselmouth_features(final_audio_path)
#             except Exception as ex:
#                 print(f"[WARN] Parselmouth failed for {sample_id}: {ex}")
#                 acoustic_features = {}
#                 acoustic_summary = "acoustic features unavailable"

#             if use_flamingo:
#                 try:
#                     speech_flamingo, tone_flamingo, flamingo_raw = generate_flamingo_speech_and_tone(
#                         audio_path=final_audio_path,
#                         model=flamingo_model,
#                         processor=flamingo_processor,
#                     )
#                 except Exception as ex:
#                     print(f"[WARN] Flamingo failed for {sample_id}: {ex}")
#                     speech_flamingo = "unclear speech"
#                     tone_flamingo = "unclear vocal tone"
#                     flamingo_raw = ""
#             else:
#                 speech_flamingo = "not generated"
#                 tone_flamingo = "not generated"
#                 flamingo_raw = ""

#             intermediate_record = {
#                 "id": sample_id,
#                 "dataset": dataset_name,
#                 "split": split,
#                 "index": idx,

#                 "source_video": str(video_path),
#                 "audio_path": str(final_audio_path),
#                 "original_audio_path": str(wav_path),

#                 # Audit files. These are not the main training audio when main_audio_mode="full_audio".
#                 "vad_continuous_audio_path": continuous_build["audio_path"],
#                 "speech_only_audio_path": None if speech_only_build is None else speech_only_build["audio_path"],

#                 "main_audio_mode": main_audio_mode,
#                 "main_audio_selection_reason": main_audio_selection_reason,
#                 "wide_vad_audio_path": None if wide_vad_build is None else wide_vad_build["audio_path"],
#                 "wide_whisper_audio_path": None if wide_whisper_build is None else wide_whisper_build["audio_path"],

#                 "utterance": utterance,
#                 "emotion": emotion,

#                 "whisper_asr_text": whisper_asr_text,
#                 "whisper_main_segment_text": whisper_main_segment.get("main_text", ""),
#                 "whisper_main_segment": whisper_main_segment,

#                 # Avoid storing full Whisper segment-level output by default because it can be large.
#                 "whisper_raw_language": whisper_language,

#                 "speech_flamingo": speech_flamingo,
#                 "tone_flamingo": tone_flamingo,
#                 "flamingo_raw": flamingo_raw,

#                 "parselmouth_features": acoustic_features,
#                 "parselmouth_acoustic_summary": acoustic_summary,

#                 "start": 0.0,
#                 "end": round(final_audio_duration, 3),
#                 "speech_timestamps_final": final_speech_timestamps,

#                 "original_audio_start": 0.0,
#                 "original_audio_end": round(duration, 3),
#                 "crop_start_original_audio": final_crop_start_original_audio,
#                 "crop_end_original_audio": final_crop_end_original_audio,

#                 # VAD crop audit boundaries.
#                 "vad_crop_start_original_audio": continuous_build["crop_start_original_audio"],
#                 "vad_crop_end_original_audio": continuous_build["crop_end_original_audio"],
#                 "vad_speech_timestamps_crop": continuous_build["speech_timestamps_crop"],
#                 "speech_timestamps_original": speech_timestamps_original,

#                 "speech_stats": speech_stats,
#                 "filter_reason": filter_reason,

#                 "metadata": row,
#             }

#             f_out.write(json_dumps(intermediate_record) + "\n")
#             written_count += 1

#             if written_count % 25 == 0:
#                 print(
#                     f"[PASS 1] Written {written_count} intermediate records | "
#                     f"skipped={skipped_count} | id={sample_id}"
#                 )

#     print("=" * 80)
#     print("Pass 1 complete.")
#     print(f"Intermediate JSONL: {intermediate_jsonl}")
#     print(f"Pass-1 skipped JSONL: {pass1_skipped_jsonl}")
#     print(f"Intermediate records written: {written_count}")
#     print(f"Pass-1 skipped: {skipped_count}")
#     print("=" * 80)

#     # Important memory cleanup before Qwen.
#     cleanup_torch_models(
#         whisper_model,
#         flamingo_model,
#         flamingo_processor,
#         vad_model,
#     )

#     return intermediate_jsonl, pass1_skipped_jsonl


# # ============================================================
# # Pass 2: Qwen-only final extraction + validation
# # ============================================================

# def build_dfew_mafw_qwen_final_pass(
#     intermediate_jsonl: Path,
#     output_root: Path,
#     dataset_name: str,
#     split: str = "train",

#     use_text_llm_extractor: bool = True,
#     use_final_validator: bool = True,
#     text_llm_model_id: str = "Qwen/Qwen2.5-14B-Instruct",

#     keep_flagged_samples: bool = True,
#     skip_validator_skip_samples: bool = True,

#     # Skip if Whisper and Flamingo speech strongly disagree.
#     # Strong quoted-speech disagreement means Flamingo's speech evidence is unreliable,
#     # and its tone evidence is likely unreliable too.
#     skip_substantial_whisper_flamingo_disagreement: bool = True,
#     min_whisper_flamingo_agreement_f1: float = 0.35,
#     min_whisper_flamingo_sequence_similarity: float = 0.35,
#     min_whisper_flamingo_length_ratio: float = 0.35,
#     min_tokens_for_agreement_check: int = 2,
# ):
#     """
#     Second pass:
#     - loads Qwen only after Whisper/Flamingo have been removed
#     - extracts final speech/tone using Qwen
#     - validates keep/flag/skip
#     - writes final JSONL
#     """
#     output_jsonl = output_root / f"{dataset_name.lower()}_{split}_validated_audio_timeline.jsonl"
#     flagged_jsonl = output_root / f"{dataset_name.lower()}_{split}_flagged.jsonl"
#     skipped_jsonl = output_root / f"{dataset_name.lower()}_{split}_qwen_skipped.jsonl"

#     if use_text_llm_extractor or use_final_validator:
#         print("Loading Qwen/text LLM for final pass...")
#         model_llm, tokenizer_llm = load_text_llm(
#             model_id=text_llm_model_id,
#         )
#     else:
#         model_llm, tokenizer_llm = None, None

#     kept_count = 0
#     flagged_count = 0
#     skipped_count = 0

#     with (
#         intermediate_jsonl.open("r", encoding="utf-8") as f_in,
#         output_jsonl.open("w", encoding="utf-8") as f_out,
#         flagged_jsonl.open("w", encoding="utf-8") as f_flag,
#         skipped_jsonl.open("w", encoding="utf-8") as f_skip,
#     ):
#         for line_idx, line in enumerate(f_in):
#             if not line.strip():
#                 continue

#             rec = json.loads(line)
#             sample_id = rec["id"]

#             whisper_asr_text = rec.get("whisper_asr_text", "")
#             whisper_main_segment_text = rec.get("whisper_main_segment_text", "")
#             whisper_text_for_speech_reference = (
#                 whisper_main_segment_text
#                 if str(whisper_main_segment_text).strip()
#                 else whisper_asr_text
#             )
#             whisper_language = rec.get("whisper_raw_language")

#             if looks_like_bad_transcript(whisper_text_for_speech_reference):
#                 skipped_count += 1
#                 skip_record = {
#                     "id": sample_id,
#                     "index": rec.get("index"),
#                     "source_video": rec.get("source_video"),
#                     "audio_path": rec.get("original_audio_path"),
#                     "selected_audio_path": rec.get("audio_path"),
#                     "reason": "empty_or_invalid_whisper_asr_final_pass",
#                     "whisper_asr_text": whisper_asr_text,
#                     "whisper_main_segment_text": whisper_main_segment_text,
#                     "whisper_language": whisper_language,
#                     "metadata": rec.get("metadata", {}),
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Empty/invalid Whisper ASR in final pass {sample_id}")
#                 continue

#             flamingo_raw = rec.get("flamingo_raw", "")
#             speech_flamingo = rec.get("speech_flamingo", "unclear speech")
#             tone_flamingo = rec.get("tone_flamingo", "unclear vocal tone")
#             acoustic_summary = rec.get("parselmouth_acoustic_summary", "acoustic features unavailable")
#             acoustic_features = rec.get("parselmouth_features", {})
#             speech_stats = rec.get("speech_stats", {})
#             emotion = rec.get("emotion")
#             utterance = rec.get("utterance", "")

#             speech_choice = choose_primary_speech_reference(
#                 whisper_asr_text=whisper_text_for_speech_reference,
#                 flamingo_speech=speech_flamingo,
#             )
#             speech_choice["full_whisper_asr_text"] = whisper_asr_text
#             speech_choice["whisper_main_segment_text"] = whisper_main_segment_text
#             speech_choice["whisper_reference_used"] = whisper_text_for_speech_reference

#             primary_speech_reference = speech_choice["primary_speech"]
#             primary_speech_source = speech_choice["primary_speech_source"]
#             speech_reference_policy = speech_choice["speech_reference_policy"]

#             flamingo_agreement_text = build_flamingo_speech_for_agreement(
#                 flamingo_raw=flamingo_raw,
#                 speech_flamingo=speech_flamingo,
#             )

#             agreement_ok, speech_agreement = check_whisper_flamingo_speech_agreement(
#                 whisper_asr_text=whisper_text_for_speech_reference,
#                 flamingo_speech_for_agreement=flamingo_agreement_text["flamingo_speech_for_agreement"],
#                 primary_speech_source=primary_speech_source,
#                 has_flamingo_quoted_speech=flamingo_agreement_text["has_flamingo_quoted_speech"],
#                 min_agreement_f1=min_whisper_flamingo_agreement_f1,
#                 min_sequence_similarity=min_whisper_flamingo_sequence_similarity,
#                 min_length_ratio=min_whisper_flamingo_length_ratio,
#                 min_tokens_for_agreement_check=min_tokens_for_agreement_check,
#             )

#             speech_agreement.update(flamingo_agreement_text)

#             force_flag_due_to_non_english_disagreement = False

#             if skip_substantial_whisper_flamingo_disagreement and not agreement_ok:
#                 if not is_english_language_code(whisper_language):
#                     force_flag_due_to_non_english_disagreement = True
#                     speech_agreement["status"] = "non_english_substantial_disagreement_flagged"
#                     speech_agreement["reason"] = (
#                         "non_english_whisper_transcript_with_substantial_flamingo_disagreement; "
#                         "sample_kept_but_flagged"
#                     )
#                     speech_agreement["force_flag"] = True
#                     speech_agreement["whisper_language"] = whisper_language
#                     print(
#                         f"[FLAG] Non-English Whisper-Flamingo disagreement {sample_id}: "
#                         f"lang={whisper_language} "
#                         f"f1={speech_agreement.get('f1')} "
#                         f"sim={speech_agreement.get('sequence_similarity')} "
#                         f"len_ratio={speech_agreement.get('length_ratio')}"
#                     )
#                 else:
#                     skipped_count += 1
#                     skip_record = {
#                         "id": sample_id,
#                         "index": rec.get("index"),
#                         "source_video": rec.get("source_video"),
#                         "audio_path": rec.get("original_audio_path"),
#                         "selected_audio_path": rec.get("audio_path"),
#                         "reason": "english_substantial_whisper_flamingo_quoted_speech_disagreement",
#                         "speech_agreement": speech_agreement,
#                         "whisper_asr_text": whisper_asr_text,
#                         "whisper_main_segment_text": whisper_main_segment_text,
#                         "whisper_language": whisper_language,
#                         "speech_flamingo": speech_flamingo,
#                         "flamingo_speech_for_agreement": speech_agreement.get("flamingo_speech_for_agreement", ""),
#                         "flamingo_quoted_speech_spans": speech_agreement.get("flamingo_quoted_speech_spans", []),
#                         "tone_flamingo": tone_flamingo,
#                         "flamingo_raw": flamingo_raw,
#                         "speech_stats": speech_stats,
#                         "metadata": rec.get("metadata", {}),
#                     }
#                     f_skip.write(json_dumps(skip_record) + "\n")
#                     print(
#                         f"[SKIP] English Whisper-Flamingo disagreement {sample_id}: "
#                         f"f1={speech_agreement.get('f1')} "
#                         f"sim={speech_agreement.get('sequence_similarity')} "
#                         f"len_ratio={speech_agreement.get('length_ratio')}"
#                     )
#                     continue

#             # Qwen is allowed to clean/refine the primary speech reference.
#             # It should not freely choose between Whisper and Flamingo.
#             if use_text_llm_extractor and (
#                 str(flamingo_raw).strip()
#                 or str(whisper_asr_text).strip()
#                 or str(primary_speech_reference).strip()
#             ):
#                 try:
#                     final_speech, final_tone, llm_raw_extraction = extract_speech_and_tone_with_llm(
#                         text=flamingo_raw,
#                         acoustic_summary=acoustic_summary,
#                         acoustic_features=acoustic_features,
#                         whisper_asr_text=whisper_text_for_speech_reference,
#                         flamingo_speech=speech_flamingo,
#                         primary_speech_reference=primary_speech_reference,
#                         primary_speech_source=primary_speech_source,
#                         model_llm=model_llm,
#                         tokenizer=tokenizer_llm,
#                     )
#                 except Exception as ex:
#                     print(f"[WARN] Qwen speech/tone extraction failed for {sample_id}: {ex}")
#                     final_speech = primary_speech_reference
#                     final_tone = tone_flamingo
#                     llm_raw_extraction = ""
#             else:
#                 final_speech = primary_speech_reference
#                 final_tone = tone_flamingo
#                 llm_raw_extraction = ""

#             if use_final_validator:
#                 try:
#                     validator_result, validator_raw = validate_sample_with_llm(
#                         dataset_name=dataset_name,
#                         emotion=emotion,
#                         whisper_asr_text=whisper_text_for_speech_reference,
#                         flamingo_speech=speech_flamingo,
#                         flamingo_tone=tone_flamingo,
#                         flamingo_raw=flamingo_raw,
#                         final_speech=final_speech,
#                         final_tone=final_tone,
#                         speech_stats=speech_stats,
#                         acoustic_summary=acoustic_summary,
#                         acoustic_features=acoustic_features,
#                         model_llm=model_llm,
#                         tokenizer=tokenizer_llm,
#                     )
#                 except Exception as ex:
#                     print(f"[WARN] Qwen validator failed for {sample_id}: {ex}")
#                     validator_result = heuristic_validate_sample(
#                         whisper_asr_text=whisper_asr_text,
#                         final_speech=final_speech,
#                         final_tone=final_tone,
#                         speech_stats=speech_stats,
#                     )
#                     validator_result["validator_error"] = str(ex)
#                     validator_raw = ""
#             else:
#                 validator_result = heuristic_validate_sample(
#                     whisper_asr_text=whisper_asr_text,
#                     final_speech=final_speech,
#                     final_tone=final_tone,
#                     speech_stats=speech_stats,
#                 )
#                 validator_raw = ""

#             keep_status = str(validator_result.get("keep_status", "flag")).strip().lower()
#             if keep_status not in {"keep", "flag", "skip"}:
#                 keep_status = "flag"
#                 validator_result["keep_status"] = "flag"
#                 validator_result["reason"] = f"invalid_keep_status_normalized; {validator_result.get('reason', '')}"

#             # If Flamingo has no quoted speech, accept the sample but force it to be flagged.
#             # This avoids wrongly skipping useful samples while recording that Flamingo speech
#             # could not be compared reliably to Whisper.
#             if (speech_agreement.get("force_flag", False) or force_flag_due_to_non_english_disagreement) and keep_status == "keep":
#                 keep_status = "flag"
#                 validator_result["keep_status"] = "flag"
#                 validator_result["reason"] = (
#                     f"forced_flag_due_to_speech_agreement_status="
#                     f"{speech_agreement.get('status')}; "
#                     f"{validator_result.get('reason', '')}"
#                 )

#             if keep_status == "skip" and skip_validator_skip_samples:
#                 skipped_count += 1
#                 skip_record = {
#                     "id": sample_id,
#                     "index": rec.get("index"),
#                     "source_video": rec.get("source_video"),
#                     "audio_path": rec.get("original_audio_path"),
#                     "continuous_audio_path": rec.get("audio_path"),
#                     "reason": "validator_skip",
#                     "validator_result": validator_result,
#                     "validator_raw": validator_raw,
#                     "speech_stats": speech_stats,
#                     "whisper_asr_text": whisper_asr_text,
#                     "flamingo_raw": flamingo_raw,
#                     "metadata": rec.get("metadata", {}),
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Qwen validator skip {sample_id}: {validator_result.get('reason', '')}")
#                 continue

#             if keep_status == "flag" and not keep_flagged_samples:
#                 skipped_count += 1
#                 skip_record = {
#                     "id": sample_id,
#                     "index": rec.get("index"),
#                     "source_video": rec.get("source_video"),
#                     "audio_path": rec.get("original_audio_path"),
#                     "continuous_audio_path": rec.get("audio_path"),
#                     "reason": "validator_flag_not_kept",
#                     "validator_result": validator_result,
#                     "validator_raw": validator_raw,
#                     "speech_stats": speech_stats,
#                     "metadata": rec.get("metadata", {}),
#                 }
#                 f_skip.write(json_dumps(skip_record) + "\n")
#                 print(f"[SKIP] Qwen validator flag not kept {sample_id}: {validator_result.get('reason', '')}")
#                 continue

#             event = {
#                 "type": "speech_emotion",
#                 "dataset": dataset_name,
#                 "split": split,

#                 "id": sample_id,
#                 "index": rec.get("index"),
#                 "source_video": rec.get("source_video"),

#                 "speaker": "speaker1",

#                 # If annotation has text, keep it. Otherwise use extracted final speech.
#                 "utterance": utterance,
#                 "speech": final_speech,
#                 "tone": final_tone,
#                 "emotion": emotion,

#                 "whisper_asr_text": whisper_asr_text,
#                 "whisper_main_segment_text": whisper_main_segment_text,
#                 "whisper_main_segment": rec.get("whisper_main_segment", {}),
#                 "whisper_text_for_speech_reference": whisper_text_for_speech_reference,
#                 "whisper_language": whisper_language,

#                 "primary_speech_reference": primary_speech_reference,
#                 "primary_speech_source": primary_speech_source,
#                 "speech_reference_policy": speech_reference_policy,
#                 "whisper_flamingo_speech_agreement": speech_agreement,
#                 "speech_reference_debug": speech_choice,
#                 "whisper_flamingo_speech_agreement": speech_agreement,
#                 "flamingo_speech_for_agreement": speech_agreement.get("flamingo_speech_for_agreement", ""),
#                 "flamingo_quoted_speech_spans": speech_agreement.get("flamingo_quoted_speech_spans", []),
#                 "flamingo_speech_for_agreement_source": speech_agreement.get("flamingo_speech_for_agreement_source", ""),

#                 "speech_flamingo": speech_flamingo,
#                 "tone_flamingo": tone_flamingo,
#                 "flamingo_raw": flamingo_raw,

#                 "speech_llm_extracted": final_speech,
#                 "tone_llm_extracted": final_tone,
#                 "llm_raw_extraction": llm_raw_extraction,

#                 "parselmouth_features": acoustic_features,
#                 "parselmouth_acoustic_summary": acoustic_summary,

#                 "validator_result": validator_result,
#                 "validator_raw": validator_raw,

#                 # final continuous crop timeline
#                 "start": rec.get("start", 0.0),
#                 "end": rec.get("end"),
#                 "speech_timestamps_final": rec.get("speech_timestamps_final", []),

#                 # original audio timeline
#                 "original_audio_start": rec.get("original_audio_start", 0.0),
#                 "original_audio_end": rec.get("original_audio_end"),
#                 "crop_start_original_audio": rec.get("crop_start_original_audio"),
#                 "crop_end_original_audio": rec.get("crop_end_original_audio"),
#                 "speech_timestamps_original": rec.get("speech_timestamps_original", []),

#                 "speech_stats": speech_stats,
#                 "filter_reason": rec.get("filter_reason"),

#                 "audio_path": rec.get("original_audio_path"),
#                 "continuous_audio_path": rec.get("audio_path"),
#                 "vad_continuous_audio_path": rec.get("vad_continuous_audio_path"),
#                 "wide_vad_audio_path": rec.get("wide_vad_audio_path"),
#                 "wide_whisper_audio_path": rec.get("wide_whisper_audio_path"),
#                 "speech_only_audio_path": rec.get("speech_only_audio_path"),
#                 "main_audio_mode": rec.get("main_audio_mode"),
#                 "main_audio_selection_reason": rec.get("main_audio_selection_reason"),

#                 "cleaning_status": "continuous_crop_validated_qwen_final_pass",
#                 "metadata": rec.get("metadata", {}),
#             }

#             event["text"] = build_target_text(event)

#             final_record = {
#                 "id": sample_id,
#                 "dataset": dataset_name,
#                 "split": split,
#                 "source_video": rec.get("source_video"),

#                 # main training audio
#                 "audio_path": rec.get("audio_path"),

#                 # original full extracted audio
#                 "original_audio_path": rec.get("original_audio_path"),

#                 # optional audit only
#                 "vad_continuous_audio_path": rec.get("vad_continuous_audio_path"),
#                 "wide_vad_audio_path": rec.get("wide_vad_audio_path"),
#                 "wide_whisper_audio_path": rec.get("wide_whisper_audio_path"),
#                 "speech_only_audio_path": rec.get("speech_only_audio_path"),

#                 "main_audio_mode": rec.get("main_audio_mode"),
#                 "main_audio_selection_reason": rec.get("main_audio_selection_reason"),

#                 "events": [event],
#                 "target_text": event["text"],

#                 "primary_speech_reference": primary_speech_reference,
#                 "primary_speech_source": primary_speech_source,
#                 "speech_reference_policy": speech_reference_policy,
#                 "whisper_flamingo_speech_agreement": speech_agreement,
#                 "instruction": (
#                     "Describe the timestamped speech, vocal tone, "
#                     "and affective event in the audio."
#                 ),
#             }

#             if keep_status == "flag":
#                 flagged_count += 1
#                 f_flag.write(json_dumps(final_record) + "\n")

#             f_out.write(json_dumps(final_record) + "\n")
#             kept_count += 1

#             if kept_count % 25 == 0:
#                 print(
#                     f"[PASS 2] Written {kept_count} final records | "
#                     f"flagged={flagged_count} | skipped={skipped_count} | id={sample_id}"
#                 )

#     print("=" * 80)
#     print("Pass 2 complete.")
#     print(f"Saved final JSONL: {output_jsonl}")
#     print(f"Saved flagged log: {flagged_jsonl}")
#     print(f"Saved Qwen skipped log: {skipped_jsonl}")
#     print(f"Kept final: {kept_count}")
#     print(f"Flagged final: {flagged_count}")
#     print(f"Qwen skipped: {skipped_count}")
#     print("=" * 80)

#     cleanup_torch_models(model_llm, tokenizer_llm)

#     return output_jsonl, flagged_jsonl, skipped_jsonl


# # ============================================================
# # Combined wrapper: pass 1, cleanup, pass 2
# # ============================================================

# def build_video_emotion_audio_timeline(
#     dataset_name: str,
#     annotation_csv: Path,
#     video_root: Path,
#     output_root: Path,
#     split: str = "train",
#     sr: int = 16000,

#     video_column_candidates=(
#         "video",
#         "video_name",
#         "file",
#         "file_name",
#         "path",
#         "clip",
#         "clip_name",
#         "Video",
#         "Video_Name",
#         "File",
#         "File_Name",
#         "Path",
#         "Clip",
#         "Clip_Name",
#     ),
#     id_column_candidates=(
#         "id",
#         "video_id",
#         "clip_id",
#         "name",
#         "video_name",
#         "ID",
#         "Video_ID",
#         "Clip_ID",
#         "Name",
#         "Video_Name",
#     ),
#     text_column_candidates=(
#         "text",
#         "caption",
#         "description",
#         "utterance",
#         "transcript",
#         "english_description",
#         "description_en",
#     ),
#     emotion_column_candidates=(
#         "emotion",
#         "label",
#         "expression",
#         "category",
#         "single_label",
#         "compound_label",
#         "Emotion",
#         "Label",
#         "Expression",
#         "Category",
#         "emotion_label",
#         "Emotion_Label",
#     ),

#     max_samples: int | None = None,

#     # VAD
#     vad_threshold: float = 0.30,
#     min_speech_duration_ms: int = 150,
#     min_silence_duration_ms: int = 300,
#     speech_pad_ms: int = 80,

#     # Main audio selection
#     # "full_audio" is safest for DFEW/MAFW because VAD may remove soft/emotional speech.
#     # The VAD continuous crop is still saved as an audit file.
#     # Other option: "vad_continuous_crop".
#     main_audio_mode: str = "wide_whisper_segment_crop",

#     # Cropping
#     continuous_left_pad_sec: float = 0.05,
#     continuous_right_pad_sec: float = 0.08,

#     # Wide crop modes:
#     # - wide_whisper_segment_crop: crop around the longest reasonable Whisper segment.
#     # - wide_vad_crop: crop around first-to-last VAD speech with larger padding.
#     # - full_audio: keep full extracted audio.
#     # - vad_continuous_crop: use tight VAD crop.
#     wide_crop_left_pad_sec: float = 0.50,
#     wide_crop_right_pad_sec: float = 0.50,
#     whisper_segment_crop_left_pad_sec: float = 0.30,
#     whisper_segment_crop_right_pad_sec: float = 0.50,
#     fallback_to_wide_vad_crop: bool = False,

#     build_speech_only_audit_audio: bool = True,
#     speech_only_merge_gap_sec: float = 0.10,
#     speech_only_silence_between_segments_sec: float = 0.08,

#     # Filtering
#     enable_speech_filtering: bool = True,
#     min_clip_duration_sec: float = 0.7,
#     min_total_speech_sec: float = 0.6,
#     min_longest_segment_sec: float = 0.35,
#     min_speech_ratio: float = 0.05,
#     max_speech_ratio: float | None = None,
#     min_speech_rms_db: float = -48.0,
#     min_speech_peak_db: float = -38.0,

#     # Whisper
#     use_whisper: bool = True,
#     whisper_model_name: str = "large-v3",

#     # Main Whisper segment reference.
#     # Useful when a tiny extra utterance appears at the beginning.
#     use_main_whisper_segment_reference: bool = True,
#     min_main_whisper_segment_duration_sec: float = 0.35,
#     min_main_whisper_segment_tokens: int = 2,

#     # Flamingo
#     use_flamingo: bool = True,
#     flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

#     # Qwen cleaner + validator
#     use_text_llm_extractor: bool = True,
#     use_final_validator: bool = True,
#     text_llm_model_id: str = "Qwen/Qwen2.5-14B-Instruct",

#     keep_flagged_samples: bool = True,
#     skip_validator_skip_samples: bool = True,

#     # Skip if Whisper and Flamingo speech strongly disagree.
#     skip_substantial_whisper_flamingo_disagreement: bool = True,
#     min_whisper_flamingo_agreement_f1: float = 0.35,
#     min_whisper_flamingo_sequence_similarity: float = 0.35,
#     min_whisper_flamingo_length_ratio: float = 0.35,
#     min_tokens_for_agreement_check: int = 2,

#     overwrite_audio: bool = False,
# ):
#     """
#     Full two-pass pipeline.

#     Pass 1:
#         VAD + Whisper + Flamingo + acoustic features
#         Writes intermediate JSONL
#         Removes Whisper/Flamingo/VAD from memory

#     Pass 2:
#         Loads Qwen
#         Runs final speech/tone extraction and validation
#         Writes final JSONL
#     """
#     intermediate_jsonl, pass1_skipped_jsonl = build_dfew_mafw_intermediate_pass(
#         dataset_name=dataset_name,
#         annotation_csv=annotation_csv,
#         video_root=video_root,
#         output_root=output_root,
#         split=split,
#         sr=sr,

#         main_audio_mode=main_audio_mode,

#         video_column_candidates=video_column_candidates,
#         id_column_candidates=id_column_candidates,
#         text_column_candidates=text_column_candidates,
#         emotion_column_candidates=emotion_column_candidates,

#         max_samples=max_samples,

#         vad_threshold=vad_threshold,
#         min_speech_duration_ms=min_speech_duration_ms,
#         min_silence_duration_ms=min_silence_duration_ms,
#         speech_pad_ms=speech_pad_ms,

#         continuous_left_pad_sec=continuous_left_pad_sec,
#         continuous_right_pad_sec=continuous_right_pad_sec,

#         wide_crop_left_pad_sec=wide_crop_left_pad_sec,
#         wide_crop_right_pad_sec=wide_crop_right_pad_sec,
#         whisper_segment_crop_left_pad_sec=whisper_segment_crop_left_pad_sec,
#         whisper_segment_crop_right_pad_sec=whisper_segment_crop_right_pad_sec,
#         fallback_to_wide_vad_crop=fallback_to_wide_vad_crop,

#         build_speech_only_audit_audio=build_speech_only_audit_audio,
#         speech_only_merge_gap_sec=speech_only_merge_gap_sec,
#         speech_only_silence_between_segments_sec=speech_only_silence_between_segments_sec,

#         enable_speech_filtering=enable_speech_filtering,
#         min_clip_duration_sec=min_clip_duration_sec,
#         min_total_speech_sec=min_total_speech_sec,
#         min_longest_segment_sec=min_longest_segment_sec,
#         min_speech_ratio=min_speech_ratio,
#         max_speech_ratio=max_speech_ratio,
#         min_speech_rms_db=min_speech_rms_db,
#         min_speech_peak_db=min_speech_peak_db,

#         use_whisper=use_whisper,
#         whisper_model_name=whisper_model_name,
#         use_main_whisper_segment_reference=use_main_whisper_segment_reference,
#         min_main_whisper_segment_duration_sec=min_main_whisper_segment_duration_sec,
#         min_main_whisper_segment_tokens=min_main_whisper_segment_tokens,

#         use_flamingo=use_flamingo,
#         flamingo_model_id=flamingo_model_id,

#         overwrite_audio=overwrite_audio,
#     )

#     output_jsonl, flagged_jsonl, qwen_skipped_jsonl = build_dfew_mafw_qwen_final_pass(
#         intermediate_jsonl=intermediate_jsonl,
#         output_root=output_root,
#         dataset_name=dataset_name,
#         split=split,

#         use_text_llm_extractor=use_text_llm_extractor,
#         use_final_validator=use_final_validator,
#         text_llm_model_id=text_llm_model_id,

#         keep_flagged_samples=keep_flagged_samples,
#         skip_validator_skip_samples=skip_validator_skip_samples,

#         skip_substantial_whisper_flamingo_disagreement=skip_substantial_whisper_flamingo_disagreement,
#         min_whisper_flamingo_agreement_f1=min_whisper_flamingo_agreement_f1,
#         min_whisper_flamingo_sequence_similarity=min_whisper_flamingo_sequence_similarity,
#         min_whisper_flamingo_length_ratio=min_whisper_flamingo_length_ratio,
#         min_tokens_for_agreement_check=min_tokens_for_agreement_check,
#     )

#     return {
#         "intermediate_jsonl": intermediate_jsonl,
#         "pass1_skipped_jsonl": pass1_skipped_jsonl,
#         "output_jsonl": output_jsonl,
#         "flagged_jsonl": flagged_jsonl,
#         "qwen_skipped_jsonl": qwen_skipped_jsonl,
#     }


# # ============================================================
# # Example usage
# # ============================================================

# if __name__ == "__main__":

#     # Example 1: DFEW CSV
#     build_video_emotion_audio_timeline(
#         dataset_name="DFEW",
#         annotation_csv=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/DFEW/train_set_1.csv"),
#         video_root=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/DFEW"),
#         output_root=Path("./dfew_validated_audio_timeline_final"),
#         split="train",

#         video_column_candidates=("video", "video_name", "file", "file_name", "path", "clip", "Video", "File"),
#         emotion_column_candidates=("emotion", "label", "expression", "category", "Emotion", "Label"),

#         sr=16000,
#         max_samples=None,

#         # Main audio:
#         # Use the wide crop around the longest reasonable Whisper segment as audio_path.
#         # If Whisper cannot find a segment, skip instead of falling back to VAD.
#         main_audio_mode="wide_whisper_segment_crop",
#         # main_audio_mode="wide_vad_crop",
#         # main_audio_mode="full_audio",
#         # main_audio_mode="vad_continuous_crop",

#         wide_crop_left_pad_sec=0.50,
#         wide_crop_right_pad_sec=0.50,
#         whisper_segment_crop_left_pad_sec=0.30,
#         whisper_segment_crop_right_pad_sec=0.50,
#         fallback_to_wide_vad_crop=False,

#         # VAD
#         vad_threshold=0.30,
#         min_speech_duration_ms=150,
#         min_silence_duration_ms=300,
#         speech_pad_ms=80,

#         # Continuous crop is the main training audio.
#         continuous_left_pad_sec=0.05,
#         continuous_right_pad_sec=0.08,

#         # Optional audit audio only.
#         build_speech_only_audit_audio=True,
#         speech_only_merge_gap_sec=0.10,
#         speech_only_silence_between_segments_sec=0.08,

#         # Filtering
#         enable_speech_filtering=True,
#         min_clip_duration_sec=0.7,
#         min_total_speech_sec=0.6,
#         min_longest_segment_sec=0.35,
#         min_speech_ratio=0.05,
#         max_speech_ratio=None,
#         min_speech_rms_db=-48.0,
#         min_speech_peak_db=-38.0,

#         # Pass 1 models
#         use_whisper=True,
#         whisper_model_name="large-v3",

#         # Use the longest reasonable Whisper segment as the speech reference.
#         # This helps when a tiny extra utterance appears at the start.
#         use_main_whisper_segment_reference=True,
#         min_main_whisper_segment_duration_sec=0.35,
#         min_main_whisper_segment_tokens=2,

#         use_flamingo=True,
#         flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

#         # Pass 2 model, loaded only after Whisper/Flamingo are removed.
#         use_text_llm_extractor=True,
#         use_final_validator=True,
#         text_llm_model_id="Qwen/Qwen2.5-14B-Instruct",

#         keep_flagged_samples=True,
#         skip_validator_skip_samples=True,

#         # If Whisper and Flamingo quoted speech strongly disagree, skip the sample.
#         # This treats Flamingo tone as unreliable when Flamingo's quoted speech read is incompatible with Whisper.
#         skip_substantial_whisper_flamingo_disagreement=True,
#         min_whisper_flamingo_agreement_f1=0.35,
#         min_whisper_flamingo_sequence_similarity=0.35,
#         min_whisper_flamingo_length_ratio=0.35,
#         min_tokens_for_agreement_check=2,

#         overwrite_audio=False,
#     )

#     # # Example 2: MAFW TXT rows like: 03747.mp4 anger
#     # build_video_emotion_audio_timeline(
#     #     dataset_name="MAFW",
#     #     annotation_csv=Path("./MAFW/train.txt"),
#     #     video_root=Path("./MAFW"),
#     #     output_root=Path("./mafw_validated_audio_timeline_final"),
#     #     split="train",
    
#     #     video_column_candidates=("video", "video_name", "file", "file_name", "path", "clip", "Video", "File"),
#     #     emotion_column_candidates=("emotion", "label", "expression", "category", "Emotion", "Label"),
    
#     #     sr=16000,
#     #     max_samples=None,
    
#     #     main_audio_mode="wide_whisper_segment_crop",
#     #     wide_crop_left_pad_sec=0.50,
#     #     wide_crop_right_pad_sec=0.50,
#     #     whisper_segment_crop_left_pad_sec=0.30,
#     #     whisper_segment_crop_right_pad_sec=0.50,
#     #     fallback_to_wide_vad_crop=False,
    
#     #     vad_threshold=0.30,
#     #     min_speech_duration_ms=150,
#     #     min_silence_duration_ms=300,
#     #     speech_pad_ms=80,
    
#     #     continuous_left_pad_sec=0.05,
#     #     continuous_right_pad_sec=0.08,
    
#     #     enable_speech_filtering=True,
#     #     min_clip_duration_sec=0.7,
#     #     min_total_speech_sec=0.6,
#     #     min_longest_segment_sec=0.35,
#     #     min_speech_ratio=0.05,
#     #     min_speech_rms_db=-48.0,
#     #     min_speech_peak_db=-38.0,
    
#     #     use_whisper=True,
#     #     whisper_model_name="large-v3",
#     #     use_main_whisper_segment_reference=True,
#     #     min_main_whisper_segment_duration_sec=0.35,
#     #     min_main_whisper_segment_tokens=2,
    
#     #     use_flamingo=True,
#     #     flamingo_model_id="nvidia/audio-flamingo-next-think-hf",
    
#     #     use_text_llm_extractor=True,
#     #     use_final_validator=True,
#     #     text_llm_model_id="Qwen/Qwen2.5-14B-Instruct",
    
#     #     keep_flagged_samples=True,
#     #     skip_validator_skip_samples=True,
    
#     #     # If Whisper and Flamingo quoted speech strongly disagree, skip the sample.
#     #     skip_substantial_whisper_flamingo_disagreement=True,
#     #     min_whisper_flamingo_agreement_f1=0.35,
#     #     min_whisper_flamingo_sequence_similarity=0.35,
#     #     min_whisper_flamingo_length_ratio=0.35,
#     #     min_tokens_for_agreement_check=2,
    
#     #     overwrite_audio=False,
#     # )


from pathlib import Path
import json
import re
import subprocess
import math
import tempfile

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import parselmouth

from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# Generic helpers
# ============================================================

def make_safe_id(x: str) -> str:
    x = str(x)
    x = Path(x).stem
    x = re.sub(r"[^a-zA-Z0-9_\-]+", "_", x)
    return x


def safe_get(row, possible_keys, default=None):
    for key in possible_keys:
        if key in row and pd.notna(row[key]):
            return row[key]
    return default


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


def normalize_text(text: str) -> str:
    """
    Unicode-aware normalization.

    The old version kept only [a-z0-9], which erased valid non-English
    Whisper transcripts and made them look empty. This keeps letters and
    numbers from any language.
    """
    text = str(text or "").lower()
    text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
    text = re.sub(r"_+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_text(text: str):
    text = normalize_text(text)
    return [] if not text else text.split()


def find_video_path(video_root: Path, video_name: str):
    video_name = str(video_name)

    candidates = [
        video_root / video_name,
        video_root / f"{video_name}.mp4",
        video_root / f"{video_name}.avi",
        video_root / f"{video_name}.mov",
        video_root / f"{video_name}.mkv",
        video_root / f"{video_name}.webm",
    ]

    for path in candidates:
        if path.exists():
            return path

    stem = Path(video_name).stem
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    for m in video_root.rglob(f"{stem}.*"):
        if m.suffix.lower() in video_exts:
            return m

    return None


def extract_audio(video_path: Path, wav_path: Path, sr: int = 16000, overwrite: bool = False):
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    if wav_path.exists() and not overwrite:
        return True

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", str(sr),
        str(wav_path),
    ]

    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return wav_path.exists()
    except subprocess.CalledProcessError:
        return False


def load_wav_mono(wav_path: Path):
    y, sr = sf.read(wav_path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, sr


def write_wav(wav_path: Path, y: np.ndarray, sr: int):
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(wav_path, y.astype(np.float32), sr)


def rms_db(y: np.ndarray, eps: float = 1e-8) -> float:
    if y is None or len(y) == 0:
        return -100.0
    rms = np.sqrt(np.mean(y ** 2))
    return float(20 * np.log10(rms + eps))


def peak_db(y: np.ndarray, eps: float = 1e-8) -> float:
    if y is None or len(y) == 0:
        return -100.0
    peak = np.max(np.abs(y))
    return float(20 * np.log10(peak + eps))


def interval_duration(intervals):
    return round(sum(max(0.0, x["end"] - x["start"]) for x in intervals), 3)


def merge_intervals(intervals, gap_sec=0.10):
    if len(intervals) == 0:
        return []

    intervals = sorted(intervals, key=lambda x: x["start"])
    merged = [dict(intervals[0])]

    for seg in intervals[1:]:
        prev = merged[-1]
        if seg["start"] - prev["end"] <= gap_sec:
            prev["end"] = max(prev["end"], seg["end"])
            prev.setdefault("merged_from", []).append({
                "start": seg["start"],
                "end": seg["end"],
            })
        else:
            merged.append(dict(seg))

    return merged


def json_dumps(x):
    return json.dumps(x, ensure_ascii=False)


# ============================================================
# Emotion label normalization
# ============================================================

DFEW_EMOTION_MAP = {
    "1": "happy",
    "2": "sad",
    "3": "neutral",
    "4": "angry",
    "5": "surprise",
    "6": "disgust",
    "7": "fear",
}

EMOTION_NORMALIZATION_MAP = {
    "happiness": "happy",
    "sadness": "sad",
    "anger": "angry",
    "surprised": "surprise",
    "neutrality": "neutral",
}


def normalize_emotion_label(x, dataset_name: str):
    """
    Normalize emotion labels while preserving unknown/custom labels.

    For DFEW numeric labels:
        1 happy, 2 sad, 3 neutral, 4 angry, 5 surprise, 6 disgust, 7 fear
    """
    if x is None:
        return None

    try:
        if pd.isna(x):
            return None
    except Exception:
        pass

    label = str(x).strip()
    if not label:
        return None

    try:
        f = float(label)
        if f.is_integer():
            label_numeric = str(int(f))
        else:
            label_numeric = label
    except Exception:
        label_numeric = label

    if str(dataset_name).upper() == "DFEW" and label_numeric in DFEW_EMOTION_MAP:
        return DFEW_EMOTION_MAP[label_numeric]

    low = label.lower().strip()
    return EMOTION_NORMALIZATION_MAP.get(low, low)



# ============================================================
# Speech source selection
# ============================================================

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
    - Flamingo speech is never used as transcript fallback.
    - If Whisper is empty/invalid, the sample is skipped in pass 2.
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


# ============================================================
# Whisper language helpers
# ============================================================

def is_english_language_code(lang):
    if lang is None:
        return False
    lang = str(lang).strip().lower()
    return lang in {"en", "eng", "english"}


def should_run_wer_for_language(whisper_language, skip_wer_for_non_english: bool = True):
    """
    Decide whether Whisper-vs-Qwen WER should run.

    WER/token overlap is unreliable for non-English data in this pipeline,
    especially for languages without whitespace word boundaries. When
    skip_wer_for_non_english=True, only English Whisper outputs are checked.
    """
    if not skip_wer_for_non_english:
        return True
    return is_english_language_code(whisper_language)



def should_force_flag_non_english_disagreement(whisper_language, agreement_ok):
    """
    If Whisper detects non-English speech, substantial Whisper-Flamingo
    disagreement should not skip the sample. Instead, keep but flag.
    """
    return (not agreement_ok) and (not is_english_language_code(whisper_language))


# ============================================================
# Whisper-Flamingo speech agreement
# ============================================================

def token_overlap_stats_for_agreement(a_text: str, b_text: str):
    """
    Compare two transcript-like strings using token overlap and sequence similarity.

    This is used to decide whether Flamingo's speech evidence is compatible with Whisper.
    If disagreement is substantial, we skip the sample because Flamingo's tone may also
    be unreliable for that clip.
    """
    a_tokens = tokenize_text(a_text)
    b_tokens = tokenize_text(b_text)

    if len(a_tokens) == 0 or len(b_tokens) == 0:
        return {
            "a_tokens": a_tokens,
            "b_tokens": b_tokens,
            "matched_tokens": [],
            "precision_a_to_b": 0.0,
            "recall_a_to_b": 0.0,
            "f1": 0.0,
            "sequence_similarity": 0.0,
            "num_a_tokens": len(a_tokens),
            "num_b_tokens": len(b_tokens),
            "length_ratio": 0.0,
        }

    a_set = set(a_tokens)
    b_set = set(b_tokens)
    matched = sorted(a_set.intersection(b_set))

    precision = len(matched) / max(1, len(a_set))
    recall = len(matched) / max(1, len(b_set))
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    a_norm = " ".join(a_tokens)
    b_norm = " ".join(b_tokens)

    import difflib
    seq_sim = difflib.SequenceMatcher(None, a_norm, b_norm).ratio()
    length_ratio = min(len(a_tokens), len(b_tokens)) / max(1, max(len(a_tokens), len(b_tokens)))

    return {
        "a_tokens": a_tokens,
        "b_tokens": b_tokens,
        "matched_tokens": matched,
        "precision_a_to_b": round(precision, 4),
        "recall_a_to_b": round(recall, 4),
        "f1": round(f1, 4),
        "sequence_similarity": round(seq_sim, 4),
        "num_a_tokens": len(a_tokens),
        "num_b_tokens": len(b_tokens),
        "length_ratio": round(length_ratio, 4),
    }


def check_whisper_flamingo_speech_agreement(
    whisper_asr_text: str,
    flamingo_speech_for_agreement: str,
    primary_speech_source: str,
    has_flamingo_quoted_speech: bool,
    min_agreement_f1: float = 0.35,
    min_sequence_similarity: float = 0.35,
    min_length_ratio: float = 0.35,
    min_tokens_for_agreement_check: int = 2,
):
    """
    Decide whether Whisper and Flamingo quoted speech differ too much.

    Important:
    - We compare Whisper only with quoted speech extracted from Flamingo output.
    - We do not compare against Flamingo's full descriptive output.
    - If Flamingo has no quoted speech, we accept the sample but flag it.
    """
    whisper = str(whisper_asr_text or "").strip()
    flamingo = str(flamingo_speech_for_agreement or "").strip()

    whisper_bad = looks_like_bad_transcript(whisper)
    flamingo_bad = looks_like_bad_transcript(flamingo)

    stats = token_overlap_stats_for_agreement(
        a_text=whisper,
        b_text=flamingo,
    )

    agreement = {
        "whisper_bad": whisper_bad,
        "flamingo_bad": flamingo_bad,
        "has_flamingo_quoted_speech": bool(has_flamingo_quoted_speech),
        "primary_speech_source": primary_speech_source,
        "min_agreement_f1": min_agreement_f1,
        "min_sequence_similarity": min_sequence_similarity,
        "min_length_ratio": min_length_ratio,
        "min_tokens_for_agreement_check": min_tokens_for_agreement_check,
        **stats,
    }

    if not has_flamingo_quoted_speech:
        agreement["status"] = "accepted_but_flag_no_flamingo_quoted_speech"
        agreement["reason"] = "flamingo_output_has_no_quoted_speech_for_agreement"
        agreement["force_flag"] = True
        return True, agreement

    if whisper_bad:
        agreement["status"] = "not_checked_whisper_weak"
        agreement["reason"] = "whisper_transcript_is_weak_or_unclear"
        agreement["force_flag"] = True
        return True, agreement

    if flamingo_bad:
        agreement["status"] = "accepted_but_flag_flamingo_quoted_speech_weak"
        agreement["reason"] = "flamingo_quoted_speech_is_weak_or_unclear"
        agreement["force_flag"] = True
        return True, agreement

    if (
        stats["num_a_tokens"] < min_tokens_for_agreement_check
        or stats["num_b_tokens"] < min_tokens_for_agreement_check
    ):
        agreement["status"] = "not_checked_too_short"
        agreement["reason"] = "too_few_tokens_for_reliable_agreement"
        agreement["force_flag"] = False
        return True, agreement

    ok = (
        stats["f1"] >= min_agreement_f1
        or stats["sequence_similarity"] >= min_sequence_similarity
    ) and stats["length_ratio"] >= min_length_ratio

    if ok:
        agreement["status"] = "agree"
        agreement["reason"] = "whisper_and_flamingo_quoted_speech_are_compatible"
        agreement["force_flag"] = False
    else:
        agreement["status"] = "substantial_disagreement"
        agreement["reason"] = "whisper_and_flamingo_quoted_speech_differ_substantially"
        agreement["force_flag"] = False

    return ok, agreement


# ============================================================
# Audio statistics and filtering
# ============================================================

def summarize_speech_segments(speech_timestamps_sec, duration: float):
    segment_durations = [
        max(0.0, seg["end"] - seg["start"])
        for seg in speech_timestamps_sec
    ]

    total_speech_duration = float(sum(segment_durations))
    longest_speech_segment = float(max(segment_durations)) if segment_durations else 0.0
    speech_ratio = float(total_speech_duration / duration) if duration > 0 else 0.0

    gaps = []
    if speech_timestamps_sec:
        sorted_segs = sorted(speech_timestamps_sec, key=lambda x: x["start"])
        prev_end = 0.0
        for seg in sorted_segs:
            if seg["start"] > prev_end:
                gaps.append(seg["start"] - prev_end)
            prev_end = max(prev_end, seg["end"])
        if duration > prev_end:
            gaps.append(duration - prev_end)

    return {
        "num_speech_segments": len(segment_durations),
        "total_speech_duration": round(total_speech_duration, 3),
        "longest_speech_segment": round(longest_speech_segment, 3),
        "speech_ratio": round(speech_ratio, 4),
        "max_non_speech_gap": round(max(gaps), 3) if gaps else 0.0,
    }


def should_keep_audio(
    duration: float,
    y_original: np.ndarray,
    y_speech_concat: np.ndarray,
    speech_timestamps_sec,
    min_clip_duration_sec: float = 0.7,
    min_total_speech_sec: float = 0.6,
    min_longest_segment_sec: float = 0.35,
    min_speech_ratio: float = 0.05,
    max_speech_ratio: float | None = None,
    min_speech_rms_db: float = -48.0,
    min_speech_peak_db: float = -38.0,
):
    speech_stats = summarize_speech_segments(speech_timestamps_sec, duration)

    energy_stats = {
        "original_rms_db": round(rms_db(y_original), 2),
        "speech_rms_db": round(rms_db(y_speech_concat), 2),
        "speech_peak_db": round(peak_db(y_speech_concat), 2),
    }

    stats = {
        **speech_stats,
        **energy_stats,
        "duration": round(duration, 3),
    }

    if duration < min_clip_duration_sec:
        return False, "clip_too_short", stats

    if speech_stats["total_speech_duration"] < min_total_speech_sec:
        return False, "too_little_total_speech", stats

    if speech_stats["longest_speech_segment"] < min_longest_segment_sec:
        return False, "speech_too_fragmented", stats

    if speech_stats["speech_ratio"] < min_speech_ratio:
        return False, "speech_ratio_too_low", stats

    if max_speech_ratio is not None and speech_stats["speech_ratio"] > max_speech_ratio:
        return False, "speech_ratio_too_high", stats

    if energy_stats["speech_rms_db"] < min_speech_rms_db:
        return False, "speech_too_quiet_rms", stats

    if energy_stats["speech_peak_db"] < min_speech_peak_db:
        return False, "speech_too_quiet_peak", stats

    return True, "keep", stats


# ============================================================
# Silero VAD
# ============================================================

def load_silero_vad():
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
    )

    (
        get_speech_timestamps,
        save_audio,
        read_audio,
        VADIterator,
        collect_chunks,
    ) = utils

    return model, get_speech_timestamps, read_audio


def get_speech_timestamps_silero(
    wav_path: Path,
    model,
    get_speech_timestamps,
    read_audio,
    sr: int = 16000,
    threshold: float = 0.30,
    min_speech_duration_ms: int = 150,
    min_silence_duration_ms: int = 300,
    speech_pad_ms: int = 80,
):
    wav = read_audio(str(wav_path), sampling_rate=sr)

    speech_timestamps = get_speech_timestamps(
        wav,
        model,
        sampling_rate=sr,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        speech_pad_ms=speech_pad_ms,
    )

    return [
        {
            "start": round(seg["start"] / sr, 3),
            "end": round(seg["end"] / sr, 3),
        }
        for seg in speech_timestamps
    ]


def build_speech_concat_array(y_full: np.ndarray, sr: int, speech_timestamps_sec):
    chunks = []

    for seg in speech_timestamps_sec:
        s = max(0, int(round(seg["start"] * sr)))
        e = min(len(y_full), int(round(seg["end"] * sr)))
        if e > s:
            chunks.append(y_full[s:e].astype(np.float32))

    if not chunks:
        return np.zeros(0, dtype=np.float32)

    return np.concatenate(chunks, axis=0)


def build_continuous_speech_crop(
    y_full: np.ndarray,
    sr: int,
    speech_timestamps_sec,
    out_wav_path: Path,
    left_pad_sec: float = 0.05,
    right_pad_sec: float = 0.08,
):
    if len(speech_timestamps_sec) == 0:
        return None

    speech_timestamps_sec = sorted(speech_timestamps_sec, key=lambda x: x["start"])

    audio_duration = len(y_full) / sr
    crop_start = max(0.0, speech_timestamps_sec[0]["start"] - left_pad_sec)
    crop_end = min(audio_duration, speech_timestamps_sec[-1]["end"] + right_pad_sec)

    if crop_end <= crop_start:
        return None

    s = max(0, int(round(crop_start * sr)))
    e = min(len(y_full), int(round(crop_end * sr)))
    if e <= s:
        return None

    y_crop = y_full[s:e].astype(np.float32)
    write_wav(out_wav_path, y_crop, sr)

    speech_timestamps_crop = []
    for seg in speech_timestamps_sec:
        inter_start = max(seg["start"], crop_start)
        inter_end = min(seg["end"], crop_end)
        if inter_end <= inter_start:
            continue

        speech_timestamps_crop.append({
            "start": round(inter_start - crop_start, 3),
            "end": round(inter_end - crop_start, 3),
            "source_start": round(inter_start, 3),
            "source_end": round(inter_end, 3),
        })

    return {
        "audio_path": str(out_wav_path),
        "duration": round(len(y_crop) / sr, 3),
        "crop_start_original_audio": round(crop_start, 3),
        "crop_end_original_audio": round(crop_end, 3),
        "speech_timestamps_crop": speech_timestamps_crop,
    }



def build_wide_interval_crop(
    y_full: np.ndarray,
    sr: int,
    crop_start_sec: float,
    crop_end_sec: float,
    speech_timestamps_sec,
    out_wav_path: Path,
):
    """
    Build a continuous crop around a chosen interval.

    Safer than tight VAD cropping:
    - keeps context and soft speech around the selected segment
    - avoids keeping the entire clip
    """
    audio_duration = len(y_full) / sr

    crop_start = max(0.0, min(audio_duration, safe_float(crop_start_sec, 0.0)))
    crop_end = max(0.0, min(audio_duration, safe_float(crop_end_sec, audio_duration)))

    if crop_end <= crop_start:
        return None

    s = max(0, int(round(crop_start * sr)))
    e = min(len(y_full), int(round(crop_end * sr)))

    if e <= s:
        return None

    y_crop = y_full[s:e].astype(np.float32)
    write_wav(out_wav_path, y_crop, sr)

    speech_timestamps_crop = []
    for seg in speech_timestamps_sec:
        seg_start = safe_float(seg["start"], 0.0)
        seg_end = safe_float(seg["end"], 0.0)

        inter_start = max(seg_start, crop_start)
        inter_end = min(seg_end, crop_end)

        if inter_end <= inter_start:
            continue

        speech_timestamps_crop.append({
            "start": round(inter_start - crop_start, 3),
            "end": round(inter_end - crop_start, 3),
            "source_start": round(inter_start, 3),
            "source_end": round(inter_end, 3),
        })

    return {
        "audio_path": str(out_wav_path),
        "duration": round(len(y_crop) / sr, 3),
        "crop_start_original_audio": round(crop_start, 3),
        "crop_end_original_audio": round(crop_end, 3),
        "speech_timestamps_crop": speech_timestamps_crop,
    }


def build_speech_only_rebuild(
    y_full: np.ndarray,
    sr: int,
    speech_timestamps_sec,
    out_wav_path: Path,
    merge_gap_sec: float = 0.10,
    silence_between_segments_sec: float = 0.08,
):
    if len(speech_timestamps_sec) == 0:
        return None

    intervals = merge_intervals(speech_timestamps_sec, gap_sec=merge_gap_sec)
    silence = np.zeros(int(round(silence_between_segments_sec * sr)), dtype=np.float32)

    chunks = []
    final_timestamps = []
    cursor = 0.0

    for seg in intervals:
        s = max(0, int(round(seg["start"] * sr)))
        e = min(len(y_full), int(round(seg["end"] * sr)))
        if e <= s:
            continue

        chunk = y_full[s:e].astype(np.float32)
        chunk_dur = len(chunk) / sr

        if chunks and len(silence) > 0:
            chunks.append(silence)
            cursor += len(silence) / sr

        start_final = cursor
        end_final = cursor + chunk_dur

        final_timestamps.append({
            "start": round(start_final, 3),
            "end": round(end_final, 3),
            "source_start": round(seg["start"], 3),
            "source_end": round(seg["end"], 3),
        })

        chunks.append(chunk)
        cursor = end_final

    if not chunks:
        return None

    y_final = np.concatenate(chunks, axis=0)
    write_wav(out_wav_path, y_final, sr)

    return {
        "audio_path": str(out_wav_path),
        "duration": round(len(y_final) / sr, 3),
        "speech_timestamps_rebuilt": final_timestamps,
        "source_intervals": intervals,
    }


# ============================================================
# Whisper ASR
# ============================================================

def load_whisper_asr(model_name: str = "large-v3", device: str | None = None):
    import whisper

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    return whisper.load_model(model_name, device=device)


def transcribe_audio_whisper(
    wav_path: Path,
    whisper_model,
    language: str | None = None,
):
    """
    Transcribe with Whisper.

    If language=None, Whisper auto-detects the spoken language.
    This is important for DFEW/MAFW because the speech is not always English.
    """
    if whisper_model is None:
        return "", {}

    try:
        kwargs = {
            "fp16": torch.cuda.is_available(),
            "verbose": False,
            "task": "transcribe",
        }

        if language is not None:
            kwargs["language"] = language

        result = whisper_model.transcribe(
            str(wav_path),
            **kwargs,
        )

        text = result.get("text", "")
        return text.strip(), result

    except Exception as ex:
        print(f"[WARN] Whisper failed on {wav_path}: {ex}")
        return "", {}



def select_main_whisper_segment_text(
    whisper_result: dict,
    min_segment_duration_sec: float = 0.35,
    min_segment_tokens: int = 2,
):
    """
    Select a stronger speech reference from Whisper segments.

    Motivation:
    In DFEW/MAFW, a short extra utterance can appear at the beginning.
    If we use the whole transcript or the first recognized phrase blindly,
    a tiny early utterance may dominate. This function picks the longest
    reasonable Whisper segment as a safer "main utterance" reference.
    """
    if not isinstance(whisper_result, dict):
        return {
            "main_text": "",
            "main_start": None,
            "main_end": None,
            "main_duration": 0.0,
            "selection_reason": "missing_whisper_result",
        }

    segments = whisper_result.get("segments", [])
    if not isinstance(segments, list) or len(segments) == 0:
        return {
            "main_text": str(whisper_result.get("text", "")).strip(),
            "main_start": None,
            "main_end": None,
            "main_duration": 0.0,
            "selection_reason": "fallback_full_whisper_text_no_segments",
        }

    candidates = []
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        start = safe_float(seg.get("start"), 0.0)
        end = safe_float(seg.get("end"), start)
        duration = max(0.0, end - start)
        tokens = tokenize_text(text)

        if not text:
            continue

        if duration < min_segment_duration_sec and len(tokens) < min_segment_tokens:
            continue

        candidates.append({
            "text": text,
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(duration, 3),
            "num_tokens": len(tokens),
        })

    if not candidates:
        return {
            "main_text": str(whisper_result.get("text", "")).strip(),
            "main_start": None,
            "main_end": None,
            "main_duration": 0.0,
            "selection_reason": "fallback_full_whisper_text_no_valid_segments",
        }

    # Prefer longer segment; token count breaks ties.
    best = sorted(
        candidates,
        key=lambda x: (x["duration"], x["num_tokens"]),
        reverse=True,
    )[0]

    return {
        "main_text": best["text"],
        "main_start": best["start"],
        "main_end": best["end"],
        "main_duration": best["duration"],
        "num_tokens": best["num_tokens"],
        "selection_reason": "longest_reasonable_whisper_segment",
        "candidate_segments": candidates,
    }

# ============================================================
# Parselmouth acoustic features
# ============================================================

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
        voiced_ratio = len(pitch_values) / max(1, len(pitch.selected_array["frequency"]))
    else:
        pitch_mean = pitch_std = pitch_min = pitch_max = pitch_range = 0.0
        voiced_ratio = 0.0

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
                0, 0, pitch_floor, pitch_ceiling, 1.3
            ),
            0.0,
        )
        shimmer_local = safe_float(
            parselmouth.praat.call(
                [snd, point_process],
                "Get shimmer (local)",
                0, 0, pitch_floor, pitch_ceiling, 1.3, 1.6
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
        "voiced_ratio": round(voiced_ratio, 4),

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
            f"average pitch {pitch_mean:.1f} Hz, pitch variation {pitch_std:.1f} Hz, range {pitch_range:.1f} Hz"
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
            f"average intensity {intensity_mean:.1f} dB, intensity variation {intensity_std:.1f} dB"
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


# ============================================================
# Flamingo speech and tone extraction
# ============================================================


def extract_quoted_spans(text: str):
    """
    Extract likely speech spans enclosed in quotation marks from Flamingo output.

    Flamingo often mentions the spoken utterance inside the thinking trace or
    final answer between quotes. These quoted spans are used only for
    Whisper-Flamingo agreement, not as the final transcript source.

    Supported quote styles:
    - double quotes: "..."
    - single quotes: '...'
    - curly double quotes: “...”
    - curly single quotes: ‘...’
    """
    text = str(text or "")

    quote_patterns = [
        r'"([^"\n]+)"',
        r"'([^'\n]+)'",
        r"“([^”\n]+)”",
        r"‘([^’\n]+)’",
    ]

    spans = []
    for pattern in quote_patterns:
        for m in re.finditer(pattern, text):
            quoted_text = m.group(1).strip()
            if not quoted_text:
                continue

            spans.append({
                "text": quoted_text,
                "start_char": m.start(),
                "end_char": m.end(),
                "quote_type": m.group(0)[0],
            })

    # Remove exact/normalized duplicates while preserving order.
    unique_spans = []
    seen = set()
    for span in sorted(spans, key=lambda x: x["start_char"]):
        key = normalize_text(span["text"])
        if not key or key in seen:
            continue
        seen.add(key)
        unique_spans.append(span)

    return unique_spans


def build_flamingo_speech_for_agreement(
    flamingo_raw: str,
    speech_flamingo: str,
):
    """
    Build the Flamingo-side speech string used for agreement with Whisper.

    Policy:
    - Prefer quoted speech extracted from Flamingo raw output.
    - If no quoted speech exists, fall back to the parsed Flamingo [Speech] field.
    - This text is only used for agreement checking.
    - The final transcript still comes from Whisper only.
    """
    quoted_spans = extract_quoted_spans(flamingo_raw)

    if quoted_spans:
        quoted_text = " ".join(span["text"] for span in quoted_spans).strip()
        return {
            "flamingo_speech_for_agreement": quoted_text,
            "flamingo_speech_for_agreement_source": "quoted_speech_from_flamingo_raw",
            "has_flamingo_quoted_speech": True,
            "flamingo_quoted_speech_spans": quoted_spans,
        }

    fallback_text = str(speech_flamingo or "").strip()
    return {
        "flamingo_speech_for_agreement": fallback_text,
        "flamingo_speech_for_agreement_source": "parsed_flamingo_speech_fallback",
        "has_flamingo_quoted_speech": False,
        "flamingo_quoted_speech_spans": [],
    }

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


def clean_model_output(text: str) -> str:
    text = str(text).strip()

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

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


def strip_timestamps(text: str) -> str:
    text = re.sub(
        r"from\s*<\|?[\d.]+\|?>s?\s*to\s*<\|?[\d.]+\|?>s?",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"<\|[\d.]+\|>s?", "", text)
    return text.strip(" .,\n\t")


def extract_speech_and_tone(text: str):
    text = clean_model_output(text)

    speech = ""
    tone = ""

    speech_match = re.search(
        r"\[speech\]\s*:?\s*(.*?)(?=\[tone\]\s*:?|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    tone_match = re.search(
        r"\[tone\]\s*:?\s*(.*)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if speech_match:
        speech = speech_match.group(1).strip(" .,\n\t")

    if tone_match:
        tone = tone_match.group(1).strip(" .,\n\t")

    speech = strip_timestamps(speech)
    tone = strip_timestamps(tone)

    if not speech:
        speech = "unclear speech"

    if not tone:
        tone = "unclear vocal tone"

    return speech, tone


@torch.inference_mode()
def generate_flamingo_speech_and_tone(
    audio_path: Path,
    model,
    processor,
    max_new_tokens: int = 1024,
):
    prompt = (

        "Reason step by step with timestamps before answering. "
        "Listen to the speech and extract the spoken words and vocal tone. "
        "Do not infer the emotion label. "
        "For [Tone], mention emotional cues such as pitch, loudness, speaking rate, pauses, tension, laughter, "
        "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
        "Final answer after thinking must be exactly in this format: "
        '[Speech]: transcript, [Tone]: description.'
    )
        # "Reason step by step with timestamps before answering. "
        # "Listen to the main foreground speaker's speech, extract the speech transcript, vocal tone and delivery. "
        # "If there are multiple speakers or overlapping voices, say so in the tone or speech field. "
        # "Do not infer the emotion label. "
        # "For [Tone], mention pitch, loudness, speaking rate, pauses, tension, laughter, "
        # "sighing, uncertainty, crying, shouting, whispering, or breathiness if audible. "
        # "If speech is not clear, say [Speech]: unclear speech. "
        # "If there is no clear tone, say [Tone]: unclear vocal tone. "
        # "Final answer after thinking must be exactly in this format: "
        # "[Speech]: transcript, [Tone]: description."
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

    speech, tone = extract_speech_and_tone(output)
    return speech, tone, output


# ============================================================
# Qwen LLM extraction from Flamingo raw + deterministic WER agreement
# ============================================================

def load_text_llm(
    model_id: str = "Qwen/Qwen2.5-14B-Instruct",
    dtype=torch.bfloat16,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    model_llm = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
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
    Parse Qwen output as JSON.

    Qwen is prompted to return only JSON, but this helper is tolerant of
    accidental code fences or extra text before/after the JSON object.
    """
    text = _strip_code_fences(text)

    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None

    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def _normalize_extracted_field(x: str) -> str:
    x = str(x or "").strip()
    x = re.sub(r"^\s*\[(speech|tone)\]\s*:?", "", x, flags=re.IGNORECASE).strip()
    x = re.sub(r"^\s*(speech|tone)\s*:?", "", x, flags=re.IGNORECASE).strip()
    x = x.strip(" \n\t\"'`")
    x = re.sub(r"\s+", " ", x)
    return x.strip()


def is_unclear_speech(text: str) -> bool:
    """
    Used only by the optional Whisper-vs-Qwen speech agreement check.
    The Qwen extractor itself does not convert unclear/empty tone to a skip.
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
    max_new_tokens: int = 256,
    # Kept as optional arguments so the function can directly replace the
    # older MAFW/DFEW extractor without changing every caller.
    acoustic_summary: str = "",
    acoustic_features: dict | None = None,
    whisper_reference: str = "",
    speech_flamingo: str = "",
    tone_flamingo: str = "",
):
    """
    Standalone reusable Qwen extractor using the same JSON logic as the
    separate post-processing script.

    Returns a dictionary:
        {
          "speech": str,
          "tone": str,
          "ok": bool,
          "reason": str,
          "qwen_raw": str,
        }

    Important policy:
    - This function does NOT skip when tone is empty.
    - Empty tone is returned as "".
    - Only empty Flamingo raw text or invalid/non-JSON Qwen output is treated
      as extraction failure.
    """
    flamingo_raw = str(flamingo_raw or "").strip()

    if not flamingo_raw:
        return {
            "speech": "",
            "tone": "",
            "ok": False,
            "reason": "empty_flamingo_raw",
            "qwen_raw": "",
        }

    system_prompt = (
        "You are an affective and emotional aware extraction model. "
        "Do not infer the emotion label. Do not invent missing tone or speech."
    )

    user_prompt = f"""
Extract the spoken speech and vocal tone from below.

Return ONLY valid JSON with exactly these keys:
{{
  "speech": "...", "tone": "..."
}}

Rules:
- Use the full text, including any thinking trace and final answer.
- The speech is the transcript/spoken words if present. It is usually scattered in segments in the text between quotation marks; concatenate quoted speech spans without repetition.
- The tone is the vocal delivery, including acoustic/emotional cues such as pitch, loudness, pace, pauses, tension, laughter, sighing, crying, shouting, whispering, breathiness, or uncertainty if mentioned.
- Summarize the tone from the full text. Be descriptive but do not add details not supported by the text.
- Do not include the emotion label as tone.
- If speech is not present, set "speech" to "".
- If tone is not present, set "tone" to "".

Text:
{flamingo_raw}
""".strip()

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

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

    generated_ids = model_llm.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs["input_ids"], generated_ids)
    ]

    qwen_raw = tokenizer.batch_decode(
        generated_ids,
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
    Deterministic final agreement check.

    Compares Whisper reference speech against Qwen-extracted speech from
    full Flamingo raw output.

    Policy:
    - If Whisper is empty/bad, skip.
    - If Qwen speech is missing, skip by default.
    - For normal-length references, keep when WER <= max_wer.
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
# Annotation loading
# ============================================================

def load_annotations(annotation_path: Path):
    """
    Robust annotation loader.

    Supports:
    1. MAFW-style TXT rows:
       03747.mp4 anger

    2. CSV with headers:
       video,emotion
       video,label
       file,category

    3. CSV without headers:
       03747.mp4,anger

    4. Whitespace-separated non-TXT files when needed.
    """
    suffix = annotation_path.suffix.lower()

    if suffix == ".txt":
        df = pd.read_csv(
            annotation_path,
            sep=r"\s+",
            header=None,
            names=["video", "emotion"],
            engine="python",
        )
        df.columns = [str(c).strip() for c in df.columns]
        return df

    # First try a normal headered CSV.
    df = pd.read_csv(annotation_path)
    df.columns = [str(c).strip() for c in df.columns]

    lower_cols = {str(c).strip().lower() for c in df.columns}
    known_cols = {
        "video", "video_name", "file", "file_name", "path", "clip", "clip_name",
        "id", "video_id", "clip_id", "name",
        "emotion", "label", "expression", "category", "single_label", "compound_label",
        "text", "caption", "description", "utterance", "transcript",
    }

    has_known_col = len(lower_cols.intersection(known_cols)) > 0

    # If no recognizable headers, retry as headerless CSV.
    if not has_known_col:
        try:
            df_no_header = pd.read_csv(annotation_path, header=None)
            if df_no_header.shape[1] >= 2:
                df_no_header = df_no_header.iloc[:, :2]
                df_no_header.columns = ["video", "emotion"]
                return df_no_header
        except Exception:
            pass

        # Last fallback: whitespace separated headerless.
        try:
            df_ws = pd.read_csv(
                annotation_path,
                sep=r"\s+",
                header=None,
                names=["video", "emotion"],
                engine="python",
            )
            if df_ws.shape[1] >= 2:
                df_ws = df_ws.iloc[:, :2]
                df_ws.columns = ["video", "emotion"]
                return df_ws
        except Exception:
            pass

    return df


# ============================================================
# Target formatting
# ============================================================

def build_target_text(event):
    tone = str(event.get("tone", "")).strip()
    tone = re.sub(r"^\[tone\]\s*:?", "", tone, flags=re.IGNORECASE).strip()
    if not tone:
        tone = "unclear vocal tone"

    speech_text = str(event.get("utterance", "")).strip()
    if not speech_text:
        speech_text = str(event.get("speech", "")).strip()
    if not speech_text:
        speech_text = "unclear speech"

    text = f'[speech] <{event["speaker"]}>: "{speech_text}"'

    text += (
        f' from <|{event["start"]:.2f}|>s to <|{event["end"]:.2f}|>s, '
        f'[tone] {tone}'
    )

    if event.get("emotion") is not None:
        text += f', [emotion] {event["emotion"]}'

    text += "."
    return text



# ============================================================
# Memory cleanup
# ============================================================

def cleanup_torch_models(*objs):
    """
    Delete large model objects and clear CUDA cache before loading the next model.

    Use this between:
        1. Whisper + Flamingo pass
        2. Qwen final pass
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


# ============================================================
# Pass 1: VAD + Whisper + Flamingo + acoustic features
# ============================================================

def build_dfew_mafw_intermediate_pass(
    dataset_name: str,
    annotation_csv: Path,
    video_root: Path,
    output_root: Path,
    split: str = "train",
    sr: int = 16000,

    video_column_candidates=(
        "video",
        "video_name",
        "file",
        "file_name",
        "path",
        "clip",
        "clip_name",
        "Video",
        "Video_Name",
        "File",
        "File_Name",
        "Path",
        "Clip",
        "Clip_Name",
    ),
    id_column_candidates=(
        "id",
        "video_id",
        "clip_id",
        "name",
        "video_name",
        "ID",
        "Video_ID",
        "Clip_ID",
        "Name",
        "Video_Name",
    ),
    text_column_candidates=(
        "text",
        "caption",
        "description",
        "utterance",
        "transcript",
        "english_description",
        "description_en",
    ),
    emotion_column_candidates=(
        "emotion",
        "label",
        "expression",
        "category",
        "single_label",
        "compound_label",
        "Emotion",
        "Label",
        "Expression",
        "Category",
        "emotion_label",
        "Emotion_Label",
    ),

    max_samples: int | None = None,

    # VAD
    vad_threshold: float = 0.30,
    min_speech_duration_ms: int = 150,
    min_silence_duration_ms: int = 300,
    speech_pad_ms: int = 80,

    # Main audio selection
    # "full_audio" is safest for DFEW/MAFW because VAD may remove soft/emotional speech.
    # The VAD continuous crop is still saved as an audit file.
    # Other option: "vad_continuous_crop".
    main_audio_mode: str = "wide_whisper_segment_crop",

    # Cropping
    continuous_left_pad_sec: float = 0.05,
    continuous_right_pad_sec: float = 0.08,

    # Wide crop modes:
    # - wide_whisper_segment_crop: crop around the longest reasonable Whisper segment.
    # - wide_vad_crop: crop around first-to-last VAD speech with larger padding.
    # - full_audio: keep full extracted audio.
    # - vad_continuous_crop: use tight VAD crop.
    wide_crop_left_pad_sec: float = 0.50,
    wide_crop_right_pad_sec: float = 0.50,
    whisper_segment_crop_left_pad_sec: float = 0.30,
    whisper_segment_crop_right_pad_sec: float = 0.50,
    fallback_to_wide_vad_crop: bool = False,

    build_speech_only_audit_audio: bool = True,
    speech_only_merge_gap_sec: float = 0.10,
    speech_only_silence_between_segments_sec: float = 0.08,

    # Filtering
    enable_speech_filtering: bool = True,
    min_clip_duration_sec: float = 0.7,
    min_total_speech_sec: float = 0.6,
    min_longest_segment_sec: float = 0.35,
    min_speech_ratio: float = 0.05,
    max_speech_ratio: float | None = None,
    min_speech_rms_db: float = -48.0,
    min_speech_peak_db: float = -38.0,

    # Whisper
    use_whisper: bool = True,
    whisper_model_name: str = "large-v3",

    # If True, pass 1 skips any sample whose selected-audio Whisper language
    # is not English. This happens before Flamingo/Qwen final processing.
    skip_non_english: bool = True,

    # Main Whisper segment reference.
    # Useful when a tiny extra utterance appears at the beginning.
    use_main_whisper_segment_reference: bool = True,
    min_main_whisper_segment_duration_sec: float = 0.35,
    min_main_whisper_segment_tokens: int = 2,

    # Flamingo
    use_flamingo: bool = True,
    flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

    overwrite_audio: bool = False,
):
    """
    First pass:
    - extracts audio
    - runs VAD
    - builds continuous crop as the main audio
    - optionally builds speech-only audit audio
    - runs Whisper
    - extracts Parselmouth features
    - runs Flamingo
    - writes intermediate JSONL

    No Qwen model is loaded in this pass.
    """
    output_root.mkdir(parents=True, exist_ok=True)

    output_audio_dir = output_root / "audio"
    output_continuous_dir = output_root / "continuous_speech_crop"
    output_speech_only_dir = output_root / "speech_only_audit"

    intermediate_jsonl = output_root / f"{dataset_name.lower()}_{split}_intermediate_no_qwen.jsonl"
    pass1_skipped_jsonl = output_root / f"{dataset_name.lower()}_{split}_pass1_skipped.jsonl"

    output_audio_dir.mkdir(parents=True, exist_ok=True)
    output_continuous_dir.mkdir(parents=True, exist_ok=True)
    output_speech_only_dir.mkdir(parents=True, exist_ok=True)

    df = load_annotations(annotation_csv)

    print("Columns:", list(df.columns))
    print("Number of rows:", len(df))

    print("Loading Silero VAD...")
    vad_model, get_speech_timestamps, read_audio = load_silero_vad()

    if use_whisper:
        print("Loading Whisper...")
        whisper_model = load_whisper_asr(model_name=whisper_model_name)
    else:
        whisper_model = None

    if use_flamingo:
        print("Loading Flamingo...")
        flamingo_model, flamingo_processor = load_flamingo_next(
            model_id=flamingo_model_id,
        )
    else:
        flamingo_model, flamingo_processor = None, None

    n = len(df) if max_samples is None else min(max_samples, len(df))

    written_count = 0
    skipped_count = 0

    with (
        intermediate_jsonl.open("w", encoding="utf-8") as f_out,
        pass1_skipped_jsonl.open("w", encoding="utf-8") as f_skip,
    ):
        for idx in range(n):
            row = df.iloc[idx].to_dict()

            video_name = safe_get(row, video_column_candidates, default=None)
            if video_name is None:
                video_name = safe_get(
                    row,
                    id_column_candidates,
                    default=f"sample_{idx}",
                )

            video_path = find_video_path(video_root, str(video_name))
            if video_path is None:
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": str(video_name),
                    "reason": "missing_video",
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] Missing video for row {idx}: {video_name}")
                continue

            sample_id_raw = safe_get(
                row,
                id_column_candidates,
                default=Path(video_path).stem,
            )
            sample_id = make_safe_id(sample_id_raw)

            utterance = safe_get(row, text_column_candidates, default="")
            utterance = "" if utterance is None else str(utterance).strip()

            emotion = safe_get(row, emotion_column_candidates, default=None)
            emotion = normalize_emotion_label(emotion, dataset_name)

            wav_path = output_audio_dir / f"{sample_id}.wav"
            continuous_wav_path = output_continuous_dir / f"{sample_id}_continuous.wav"
            speech_only_wav_path = output_speech_only_dir / f"{sample_id}_speech_only.wav"

            ok = extract_audio(
                video_path=video_path,
                wav_path=wav_path,
                sr=sr,
                overwrite=overwrite_audio,
            )

            if not ok:
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "reason": "audio_extraction_failed",
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] Audio extraction failed: {video_path}")
                continue

            try:
                y_original, read_sr = load_wav_mono(wav_path)
                if read_sr != sr:
                    raise ValueError(f"Expected {sr} Hz but found {read_sr}")
            except Exception as ex:
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "audio_path": str(wav_path),
                    "reason": "could_not_read_wav",
                    "error": str(ex),
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] Could not read wav {wav_path}: {ex}")
                continue

            duration = len(y_original) / sr

            if duration <= 0:
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "audio_path": str(wav_path),
                    "reason": "empty_audio",
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] Empty audio: {wav_path}")
                continue

            speech_timestamps_original = get_speech_timestamps_silero(
                wav_path=wav_path,
                model=vad_model,
                get_speech_timestamps=get_speech_timestamps,
                read_audio=read_audio,
                sr=sr,
                threshold=vad_threshold,
                min_speech_duration_ms=min_speech_duration_ms,
                min_silence_duration_ms=min_silence_duration_ms,
                speech_pad_ms=speech_pad_ms,
            )

            if len(speech_timestamps_original) == 0:
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "audio_path": str(wav_path),
                    "duration": round(duration, 3),
                    "reason": "no_speech_detected",
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] No speech detected: {sample_id}")
                continue

            y_speech_concat = build_speech_concat_array(
                y_full=y_original,
                sr=sr,
                speech_timestamps_sec=speech_timestamps_original,
            )

            keep, filter_reason, speech_stats = should_keep_audio(
                duration=duration,
                y_original=y_original,
                y_speech_concat=y_speech_concat,
                speech_timestamps_sec=speech_timestamps_original,
                min_clip_duration_sec=min_clip_duration_sec,
                min_total_speech_sec=min_total_speech_sec,
                min_longest_segment_sec=min_longest_segment_sec,
                min_speech_ratio=min_speech_ratio,
                max_speech_ratio=max_speech_ratio,
                min_speech_rms_db=min_speech_rms_db,
                min_speech_peak_db=min_speech_peak_db,
            )

            if enable_speech_filtering and not keep:
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "audio_path": str(wav_path),
                    "duration": round(duration, 3),
                    "reason": filter_reason,
                    "speech_stats": speech_stats,
                    "speech_timestamps_original": speech_timestamps_original,
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] {sample_id}: {filter_reason} | {speech_stats}")
                continue

            continuous_build = build_continuous_speech_crop(
                y_full=y_original,
                sr=sr,
                speech_timestamps_sec=speech_timestamps_original,
                out_wav_path=continuous_wav_path,
                left_pad_sec=continuous_left_pad_sec,
                right_pad_sec=continuous_right_pad_sec,
            )

            if continuous_build is None:
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "audio_path": str(wav_path),
                    "reason": "continuous_crop_failed",
                    "speech_stats": speech_stats,
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] Continuous crop failed: {sample_id}")
                continue

            if build_speech_only_audit_audio:
                speech_only_build = build_speech_only_rebuild(
                    y_full=y_original,
                    sr=sr,
                    speech_timestamps_sec=speech_timestamps_original,
                    out_wav_path=speech_only_wav_path,
                    merge_gap_sec=speech_only_merge_gap_sec,
                    silence_between_segments_sec=speech_only_silence_between_segments_sec,
                )
            else:
                speech_only_build = None

            # ------------------------------------------------------------
            # Main audio policy
            # ------------------------------------------------------------
            # First run Whisper on the full extracted audio. This lets us select
            # the main utterance using Whisper segments before deciding the final
            # crop. This avoids the failure mode where a tiny early utterance is
            # kept while the main utterance is removed by VAD.
            whisper_asr_text_full = ""
            whisper_raw_full = {}
            whisper_main_segment = {
                "main_text": "",
                "main_start": None,
                "main_end": None,
                "main_duration": 0.0,
                "selection_reason": "whisper_disabled",
            }

            if use_whisper:
                whisper_asr_text_full, whisper_raw_full = transcribe_audio_whisper(
                    wav_path=wav_path,
                    whisper_model=whisper_model,
                    language=None,
                )

                if use_main_whisper_segment_reference:
                    whisper_main_segment = select_main_whisper_segment_text(
                        whisper_result=whisper_raw_full,
                        min_segment_duration_sec=min_main_whisper_segment_duration_sec,
                        min_segment_tokens=min_main_whisper_segment_tokens,
                    )

            wide_vad_wav_path = output_continuous_dir / f"{sample_id}_wide_vad.wav"
            wide_whisper_wav_path = output_continuous_dir / f"{sample_id}_wide_whisper.wav"

            wide_vad_build = build_wide_interval_crop(
                y_full=y_original,
                sr=sr,
                crop_start_sec=speech_timestamps_original[0]["start"] - wide_crop_left_pad_sec,
                crop_end_sec=speech_timestamps_original[-1]["end"] + wide_crop_right_pad_sec,
                speech_timestamps_sec=speech_timestamps_original,
                out_wav_path=wide_vad_wav_path,
            )

            wide_whisper_build = None
            if (
                whisper_main_segment.get("main_start") is not None
                and whisper_main_segment.get("main_end") is not None
                and safe_float(whisper_main_segment.get("main_end")) > safe_float(whisper_main_segment.get("main_start"))
            ):
                wide_whisper_build = build_wide_interval_crop(
                    y_full=y_original,
                    sr=sr,
                    crop_start_sec=safe_float(whisper_main_segment["main_start"]) - whisper_segment_crop_left_pad_sec,
                    crop_end_sec=safe_float(whisper_main_segment["main_end"]) + whisper_segment_crop_right_pad_sec,
                    speech_timestamps_sec=speech_timestamps_original,
                    out_wav_path=wide_whisper_wav_path,
                )

            if main_audio_mode == "wide_whisper_segment_crop":
                if wide_whisper_build is not None:
                    chosen_build = wide_whisper_build
                    main_audio_selection_reason = "wide_crop_around_longest_reasonable_whisper_segment"
                elif fallback_to_wide_vad_crop and wide_vad_build is not None:
                    chosen_build = wide_vad_build
                    main_audio_selection_reason = "fallback_wide_vad_crop_because_whisper_segment_missing"
                else:
                    chosen_build = None
                    main_audio_selection_reason = "failed_wide_whisper_segment_crop"

                if chosen_build is None:
                    skipped_count += 1
                    skip_record = {
                        "index": idx,
                        "id": sample_id,
                        "source_video": str(video_path),
                        "audio_path": str(wav_path),
                        "reason": "main_audio_crop_failed",
                        "main_audio_mode": main_audio_mode,
                        "main_audio_selection_reason": main_audio_selection_reason,
                        "whisper_main_segment": whisper_main_segment,
                        "speech_stats": speech_stats,
                        "metadata": row,
                    }
                    f_skip.write(json_dumps(skip_record) + "\n")
                    print(f"[SKIP] Main audio crop failed: {sample_id}")
                    continue

                final_audio_path = Path(chosen_build["audio_path"])
                final_audio_duration = chosen_build["duration"]
                final_speech_timestamps = chosen_build["speech_timestamps_crop"]
                final_crop_start_original_audio = chosen_build["crop_start_original_audio"]
                final_crop_end_original_audio = chosen_build["crop_end_original_audio"]

            elif main_audio_mode == "wide_vad_crop":
                if wide_vad_build is None:
                    skipped_count += 1
                    skip_record = {
                        "index": idx,
                        "id": sample_id,
                        "source_video": str(video_path),
                        "audio_path": str(wav_path),
                        "reason": "wide_vad_crop_failed",
                        "speech_stats": speech_stats,
                        "metadata": row,
                    }
                    f_skip.write(json_dumps(skip_record) + "\n")
                    print(f"[SKIP] Wide VAD crop failed: {sample_id}")
                    continue

                final_audio_path = Path(wide_vad_build["audio_path"])
                final_audio_duration = wide_vad_build["duration"]
                final_speech_timestamps = wide_vad_build["speech_timestamps_crop"]
                final_crop_start_original_audio = wide_vad_build["crop_start_original_audio"]
                final_crop_end_original_audio = wide_vad_build["crop_end_original_audio"]
                main_audio_selection_reason = "wide_crop_around_first_to_last_vad_speech"

            elif main_audio_mode == "full_audio":
                final_audio_path = wav_path
                final_audio_duration = round(duration, 3)
                final_speech_timestamps = [
                    {
                        "start": seg["start"],
                        "end": seg["end"],
                        "source_start": seg["start"],
                        "source_end": seg["end"],
                    }
                    for seg in speech_timestamps_original
                ]
                final_crop_start_original_audio = 0.0
                final_crop_end_original_audio = round(duration, 3)
                main_audio_selection_reason = "full_audio_preserves_all_speech_vad_used_for_filtering_only"

            elif main_audio_mode == "vad_continuous_crop":
                final_audio_path = Path(continuous_build["audio_path"])
                final_audio_duration = continuous_build["duration"]
                final_speech_timestamps = continuous_build["speech_timestamps_crop"]
                final_crop_start_original_audio = continuous_build["crop_start_original_audio"]
                final_crop_end_original_audio = continuous_build["crop_end_original_audio"]
                main_audio_selection_reason = "tight_vad_continuous_crop"

            else:
                raise ValueError(
                    f"Unknown main_audio_mode={main_audio_mode}. "
                    "Use 'wide_whisper_segment_crop', 'wide_vad_crop', "
                    "'full_audio', or 'vad_continuous_crop'."
                )

            # Re-run Whisper on the chosen final audio crop so the transcript
            # matches the actual training audio. If final audio is full audio,
            # reuse the full-audio result.
            if use_whisper and str(final_audio_path) == str(wav_path):
                whisper_asr_text = whisper_asr_text_full
                whisper_raw = whisper_raw_full
            elif use_whisper:
                whisper_asr_text, whisper_raw = transcribe_audio_whisper(
                    wav_path=final_audio_path,
                    whisper_model=whisper_model,
                    language=None,
                )
            else:
                whisper_asr_text = ""
                whisper_raw = {}

            whisper_language = whisper_raw.get("language") if isinstance(whisper_raw, dict) else None

            if use_whisper and skip_non_english and not is_english_language_code(whisper_language):
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "audio_path": str(wav_path),
                    "selected_audio_path": str(final_audio_path),
                    "reason": "non_english_whisper_language",
                    "whisper_asr_text": whisper_asr_text,
                    "whisper_language": whisper_language,
                    "main_audio_mode": main_audio_mode,
                    "main_audio_selection_reason": main_audio_selection_reason,
                    "whisper_main_segment": whisper_main_segment,
                    "speech_stats": speech_stats,
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] Non-English Whisper language: {sample_id} | lang={whisper_language}")
                continue

            if use_whisper and looks_like_bad_transcript(whisper_asr_text):
                skipped_count += 1
                skip_record = {
                    "index": idx,
                    "id": sample_id,
                    "source_video": str(video_path),
                    "audio_path": str(wav_path),
                    "selected_audio_path": str(final_audio_path),
                    "reason": "empty_or_invalid_whisper_asr",
                    "whisper_asr_text": whisper_asr_text,
                    "whisper_language": whisper_language,
                    "main_audio_mode": main_audio_mode,
                    "main_audio_selection_reason": main_audio_selection_reason,
                    "whisper_main_segment": whisper_main_segment,
                    "speech_stats": speech_stats,
                    "metadata": row,
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] Empty/invalid Whisper ASR: {sample_id}")
                continue

            try:
                acoustic_features, acoustic_summary = extract_parselmouth_features(final_audio_path)
            except Exception as ex:
                print(f"[WARN] Parselmouth failed for {sample_id}: {ex}")
                acoustic_features = {}
                acoustic_summary = "acoustic features unavailable"

            if use_flamingo:
                try:
                    speech_flamingo, tone_flamingo, flamingo_raw = generate_flamingo_speech_and_tone(
                        audio_path=final_audio_path,
                        model=flamingo_model,
                        processor=flamingo_processor,
                    )
                except Exception as ex:
                    print(f"[WARN] Flamingo failed for {sample_id}: {ex}")
                    speech_flamingo = "unclear speech"
                    tone_flamingo = "unclear vocal tone"
                    flamingo_raw = ""
            else:
                speech_flamingo = "not generated"
                tone_flamingo = "not generated"
                flamingo_raw = ""

            intermediate_record = {
                "id": sample_id,
                "dataset": dataset_name,
                "split": split,
                "index": idx,

                "source_video": str(video_path),
                "audio_path": str(final_audio_path),
                "original_audio_path": str(wav_path),

                # Audit files. These are not the main training audio when main_audio_mode="full_audio".
                "vad_continuous_audio_path": continuous_build["audio_path"],
                "speech_only_audio_path": None if speech_only_build is None else speech_only_build["audio_path"],

                "main_audio_mode": main_audio_mode,
                "main_audio_selection_reason": main_audio_selection_reason,
                "wide_vad_audio_path": None if wide_vad_build is None else wide_vad_build["audio_path"],
                "wide_whisper_audio_path": None if wide_whisper_build is None else wide_whisper_build["audio_path"],

                "utterance": utterance,
                "emotion": emotion,

                "whisper_asr_text": whisper_asr_text,
                "whisper_main_segment_text": whisper_main_segment.get("main_text", ""),
                "whisper_main_segment": whisper_main_segment,

                # Avoid storing full Whisper segment-level output by default because it can be large.
                "whisper_raw_language": whisper_language,

                "speech_flamingo": speech_flamingo,
                "tone_flamingo": tone_flamingo,
                "flamingo_raw": flamingo_raw,

                "parselmouth_features": acoustic_features,
                "parselmouth_acoustic_summary": acoustic_summary,

                "start": 0.0,
                "end": round(final_audio_duration, 3),
                "speech_timestamps_final": final_speech_timestamps,

                "original_audio_start": 0.0,
                "original_audio_end": round(duration, 3),
                "crop_start_original_audio": final_crop_start_original_audio,
                "crop_end_original_audio": final_crop_end_original_audio,

                # VAD crop audit boundaries.
                "vad_crop_start_original_audio": continuous_build["crop_start_original_audio"],
                "vad_crop_end_original_audio": continuous_build["crop_end_original_audio"],
                "vad_speech_timestamps_crop": continuous_build["speech_timestamps_crop"],
                "speech_timestamps_original": speech_timestamps_original,

                "speech_stats": speech_stats,
                "filter_reason": filter_reason,

                "metadata": row,
            }

            f_out.write(json_dumps(intermediate_record) + "\n")
            written_count += 1

            if written_count % 25 == 0:
                print(
                    f"[PASS 1] Written {written_count} intermediate records | "
                    f"skipped={skipped_count} | id={sample_id}"
                )

    print("=" * 80)
    print("Pass 1 complete.")
    print(f"Intermediate JSONL: {intermediate_jsonl}")
    print(f"Pass-1 skipped JSONL: {pass1_skipped_jsonl}")
    print(f"Intermediate records written: {written_count}")
    print(f"Pass-1 skipped: {skipped_count}")
    print("=" * 80)

    # Important memory cleanup before Qwen.
    cleanup_torch_models(
        whisper_model,
        flamingo_model,
        flamingo_processor,
        vad_model,
    )

    return intermediate_jsonl, pass1_skipped_jsonl


# ============================================================
# Pass 2: Qwen-only final extraction + WER agreement
# ============================================================

def build_dfew_mafw_qwen_final_pass(
    intermediate_jsonl: Path,
    output_root: Path,
    dataset_name: str,
    split: str = "train",

    use_text_llm_extractor: bool = True,
    text_llm_model_id: str = "Qwen/Qwen2.5-14B-Instruct",

    # Final deterministic agreement check:
    # Whisper reference vs Qwen-extracted speech from Flamingo raw.
    use_qwen_speech_wer_agreement: bool = True,
    max_qwen_speech_wer: float = 0.40,
    min_qwen_speech_sequence_similarity: float = 0.50,
    min_words_for_wer: int = 4,
    skip_missing_qwen_speech_for_agreement: bool = True,
    skip_wer_for_non_english: bool = True,

    # Final JSONL size:
    # False keeps the saved training records compact.
    # True keeps a small nested debug block for auditing.
    keep_debug_fields: bool = False,
):
    """
    Second pass:
    - loads Qwen only after Whisper/Flamingo/VAD have been removed
    - extracts qwen_extracted_speech and qwen_extracted_tone from full Flamingo raw output
    - does not skip merely because the extracted tone is empty
    - optionally skips if English Whisper and qwen_extracted_speech disagree by WER/similarity
    - skips WER for non-English Whisper language when skip_wer_for_non_english=True
    - writes final JSONL

    Final training fields:
    - final_speech / event["speech"] / event["utterance"] use Whisper reference
    - final_tone / event["tone"] use Qwen-extracted tone

    Final records are compact by default. Set keep_debug_fields=True to keep
    a small nested debug block for auditing.
    """
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    output_jsonl = output_root / f"{dataset_name.lower()}_{split}_audio_timeline_qwen_wer.jsonl"
    skipped_jsonl = output_root / f"{dataset_name.lower()}_{split}_qwen_wer_skipped.jsonl"

    if use_text_llm_extractor:
        print("Loading Qwen/text LLM for final pass...")
        model_llm, tokenizer_llm = load_text_llm(
            model_id=text_llm_model_id,
        )
    else:
        model_llm, tokenizer_llm = None, None

    kept_count = 0
    skipped_count = 0

    with (
        intermediate_jsonl.open("r", encoding="utf-8") as f_in,
        output_jsonl.open("w", encoding="utf-8") as f_out,
        skipped_jsonl.open("w", encoding="utf-8") as f_skip,
    ):
        for line_idx, line in enumerate(f_in):
            if not line.strip():
                continue

            rec = json.loads(line)
            sample_id = rec["id"]

            whisper_asr_text = rec.get("whisper_asr_text", "")
            whisper_main_segment_text = rec.get("whisper_main_segment_text", "")
            whisper_text_for_speech_reference = (
                whisper_main_segment_text
                if str(whisper_main_segment_text).strip()
                else whisper_asr_text
            )
            whisper_language = rec.get("whisper_raw_language")

            if looks_like_bad_transcript(whisper_text_for_speech_reference):
                skipped_count += 1
                skip_record = {
                    "id": sample_id,
                    "index": rec.get("index"),
                    "source_video": rec.get("source_video"),
                    "audio_path": rec.get("original_audio_path"),
                    "selected_audio_path": rec.get("audio_path"),
                    "reason": "empty_or_invalid_whisper_asr_final_pass",
                    "whisper_asr_text": whisper_asr_text,
                    "whisper_main_segment_text": whisper_main_segment_text,
                    "whisper_language": whisper_language,
                    "metadata": rec.get("metadata", {}),
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(f"[SKIP] Empty/invalid Whisper ASR in final pass {sample_id}")
                continue

            flamingo_raw = rec.get("flamingo_raw", "")
            speech_flamingo = rec.get("speech_flamingo", "")
            tone_flamingo = rec.get("tone_flamingo", "")
            acoustic_summary = rec.get("parselmouth_acoustic_summary", "acoustic features unavailable")
            acoustic_features = rec.get("parselmouth_features", {})
            speech_stats = rec.get("speech_stats", {})
            emotion = rec.get("emotion")
            annotation_utterance = str(rec.get("utterance", "") or "").strip()

            speech_choice = choose_primary_speech_reference(
                whisper_asr_text=whisper_text_for_speech_reference,
                flamingo_speech=speech_flamingo,
            )
            speech_choice["full_whisper_asr_text"] = whisper_asr_text
            speech_choice["whisper_main_segment_text"] = whisper_main_segment_text
            speech_choice["whisper_reference_used"] = whisper_text_for_speech_reference

            primary_speech_reference = speech_choice["primary_speech"]
            primary_speech_source = speech_choice["primary_speech_source"]
            speech_reference_policy = speech_choice["speech_reference_policy"]

            if use_text_llm_extractor:
                try:
                    qwen_extraction = extract_speech_tone_from_flamingo_raw_with_qwen(
                        flamingo_raw=flamingo_raw,
                        model_llm=model_llm,
                        tokenizer=tokenizer_llm,
                        acoustic_summary=acoustic_summary,
                        acoustic_features=acoustic_features,
                        whisper_reference=primary_speech_reference,
                        speech_flamingo=speech_flamingo,
                        tone_flamingo=tone_flamingo,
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
                    skipped_count += 1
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
                        "speech_flamingo": speech_flamingo,
                        "tone_flamingo": tone_flamingo,
                        "flamingo_raw": flamingo_raw,
                        "metadata": rec.get("metadata", {}),
                    }
                    f_skip.write(json_dumps(skip_record) + "\n")
                    print(f"[SKIP] Qwen extraction failed for {sample_id}: {qwen_extraction.get('reason')}")
                    continue

                qwen_extracted_speech = qwen_extraction.get("speech", "").strip()
                qwen_extracted_tone = qwen_extraction.get("tone", "").strip()
                qwen_raw_extraction = qwen_extraction.get("qwen_raw", "")
                qwen_extraction_error = None
            else:
                # Mostly for debugging without Qwen. Final tone then falls back to direct Flamingo tone.
                qwen_extraction = {
                    "speech": "",
                    "tone": str(tone_flamingo or "").strip(),
                    "ok": True,
                    "reason": "text_llm_extractor_disabled",
                    "qwen_raw": "",
                }
                qwen_extracted_speech = ""
                qwen_extracted_tone = str(tone_flamingo or "").strip()
                qwen_raw_extraction = ""
                qwen_extraction_error = None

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
                skipped_count += 1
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
                    "speech_flamingo": speech_flamingo,
                    "tone_flamingo": tone_flamingo,
                    "flamingo_raw": flamingo_raw,
                    "speech_stats": speech_stats,
                    "metadata": rec.get("metadata", {}),
                }
                f_skip.write(json_dumps(skip_record) + "\n")
                print(
                    f"[SKIP] Whisper-Qwen speech disagreement {sample_id}: "
                    f"wer={qwen_speech_agreement.get('wer')} "
                    f"sim={qwen_speech_agreement.get('sequence_similarity')} "
                    f"status={qwen_speech_agreement.get('status')}"
                )
                continue

            # Final training policy.
            # Speech remains Whisper because Qwen only reads Flamingo text.
            # Tone is Qwen-cleaned/extracted from Flamingo raw output.
            final_speech = primary_speech_reference
            final_tone = qwen_extracted_tone
            event_utterance = annotation_utterance if annotation_utterance else final_speech

            # Keep final saved records compact:
            # - no raw Flamingo output
            # - no raw Qwen output
            # - no duplicated full debug dictionaries
            # - no repeated top-level speech/tone aliases
            event = {
                "type": "speech_emotion",
                "dataset": dataset_name,
                "split": split,
                "id": sample_id,
                "index": rec.get("index"),
                "speaker": "speaker1",
                "utterance": event_utterance,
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
            }

            if keep_debug_fields:
                final_record["debug"] = {
                    "whisper_asr_text": whisper_asr_text,
                    "whisper_main_segment_text": whisper_main_segment_text,
                    "whisper_language": whisper_language,
                    "whisper_reference_used": primary_speech_reference,
                    "qwen_extracted_speech": qwen_extracted_speech,
                    "qwen_extracted_tone": qwen_extracted_tone,
                    "qwen_speech_agreement": qwen_speech_agreement,
                    "speech_flamingo": speech_flamingo,
                    "tone_flamingo": tone_flamingo,
                    "parselmouth_acoustic_summary": acoustic_summary,
                    "speech_stats": speech_stats,
                    "main_audio_mode": rec.get("main_audio_mode"),
                    "main_audio_selection_reason": rec.get("main_audio_selection_reason"),
                    "crop_start_original_audio": rec.get("crop_start_original_audio"),
                    "crop_end_original_audio": rec.get("crop_end_original_audio"),
                }

            f_out.write(json_dumps(final_record) + "\n")
            kept_count += 1

            if kept_count % 25 == 0:
                print(
                    f"[PASS 2] Written {kept_count} final records | "
                    f"skipped={skipped_count} | id={sample_id}"
                )

    print("=" * 80)
    print("Pass 2 complete.")
    print(f"Saved final JSONL: {output_jsonl}")
    print(f"Saved Qwen/WER skipped log: {skipped_jsonl}")
    print(f"Kept final: {kept_count}")
    print(f"Skipped final: {skipped_count}")
    print("=" * 80)

    cleanup_torch_models(model_llm, tokenizer_llm)

    return output_jsonl, skipped_jsonl


# ============================================================
# Combined wrapper: pass 1, cleanup, pass 2
# ============================================================

def build_video_emotion_audio_timeline(
    dataset_name: str,
    annotation_csv: Path,
    video_root: Path,
    output_root: Path,
    split: str = "train",
    sr: int = 16000,

    video_column_candidates=(
        "video",
        "video_name",
        "file",
        "file_name",
        "path",
        "clip",
        "clip_name",
        "Video",
        "Video_Name",
        "File",
        "File_Name",
        "Path",
        "Clip",
        "Clip_Name",
    ),
    id_column_candidates=(
        "id",
        "video_id",
        "clip_id",
        "name",
        "video_name",
        "ID",
        "Video_ID",
        "Clip_ID",
        "Name",
        "Video_Name",
    ),
    text_column_candidates=(
        "text",
        "caption",
        "description",
        "utterance",
        "transcript",
        "english_description",
        "description_en",
    ),
    emotion_column_candidates=(
        "emotion",
        "label",
        "expression",
        "category",
        "single_label",
        "compound_label",
        "Emotion",
        "Label",
        "Expression",
        "Category",
        "emotion_label",
        "Emotion_Label",
    ),

    max_samples: int | None = None,

    # VAD
    vad_threshold: float = 0.30,
    min_speech_duration_ms: int = 150,
    min_silence_duration_ms: int = 300,
    speech_pad_ms: int = 80,

    # Main audio selection
    # "full_audio" is safest for DFEW/MAFW because VAD may remove soft/emotional speech.
    # The VAD continuous crop is still saved as an audit file.
    # Other option: "vad_continuous_crop".
    main_audio_mode: str = "wide_whisper_segment_crop",

    # Cropping
    continuous_left_pad_sec: float = 0.05,
    continuous_right_pad_sec: float = 0.08,

    # Wide crop modes:
    # - wide_whisper_segment_crop: crop around the longest reasonable Whisper segment.
    # - wide_vad_crop: crop around first-to-last VAD speech with larger padding.
    # - full_audio: keep full extracted audio.
    # - vad_continuous_crop: use tight VAD crop.
    wide_crop_left_pad_sec: float = 0.50,
    wide_crop_right_pad_sec: float = 0.50,
    whisper_segment_crop_left_pad_sec: float = 0.30,
    whisper_segment_crop_right_pad_sec: float = 0.50,
    fallback_to_wide_vad_crop: bool = False,

    build_speech_only_audit_audio: bool = True,
    speech_only_merge_gap_sec: float = 0.10,
    speech_only_silence_between_segments_sec: float = 0.08,

    # Filtering
    enable_speech_filtering: bool = True,
    min_clip_duration_sec: float = 0.7,
    min_total_speech_sec: float = 0.6,
    min_longest_segment_sec: float = 0.35,
    min_speech_ratio: float = 0.05,
    max_speech_ratio: float | None = None,
    min_speech_rms_db: float = -48.0,
    min_speech_peak_db: float = -38.0,

    # Whisper
    use_whisper: bool = True,
    whisper_model_name: str = "large-v3",

    # If True, pass 1 skips any sample whose selected-audio Whisper language
    # is not English. This happens before Flamingo/Qwen final processing.
    skip_non_english: bool = True,

    # Main Whisper segment reference.
    # Useful when a tiny extra utterance appears at the beginning.
    use_main_whisper_segment_reference: bool = True,
    min_main_whisper_segment_duration_sec: float = 0.35,
    min_main_whisper_segment_tokens: int = 2,

    # Flamingo
    use_flamingo: bool = True,
    flamingo_model_id: str = "nvidia/audio-flamingo-next-think-hf",

    # Qwen final extraction + deterministic WER agreement
    use_text_llm_extractor: bool = True,
    text_llm_model_id: str = "Qwen/Qwen2.5-14B-Instruct",
    use_qwen_speech_wer_agreement: bool = True,
    max_qwen_speech_wer: float = 0.40,
    min_qwen_speech_sequence_similarity: float = 0.50,
    min_words_for_wer: int = 4,
    skip_missing_qwen_speech_for_agreement: bool = True,
    skip_wer_for_non_english: bool = True,

    # Final JSONL size:
    keep_debug_fields: bool = False,

    overwrite_audio: bool = False,
):
    """
    Full two-pass pipeline.

    Pass 1:
        VAD + Whisper + Flamingo + acoustic features
        Skips non-English samples when skip_non_english=True
        Writes intermediate JSONL
        Removes Whisper/Flamingo/VAD from memory

    Pass 2:
        Loads Qwen
        Extracts speech/tone from Flamingo raw
        Uses Qwen tone as final tone; empty tone is allowed and handled by target formatting
        Uses WER agreement between Whisper and Qwen speech only for English
        Skips WER agreement for non-English Whisper language by default
        Writes final JSONL
    """
    intermediate_jsonl, pass1_skipped_jsonl = build_dfew_mafw_intermediate_pass(
        dataset_name=dataset_name,
        annotation_csv=annotation_csv,
        video_root=video_root,
        output_root=output_root,
        split=split,
        sr=sr,

        main_audio_mode=main_audio_mode,

        video_column_candidates=video_column_candidates,
        id_column_candidates=id_column_candidates,
        text_column_candidates=text_column_candidates,
        emotion_column_candidates=emotion_column_candidates,

        max_samples=max_samples,

        vad_threshold=vad_threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        speech_pad_ms=speech_pad_ms,

        continuous_left_pad_sec=continuous_left_pad_sec,
        continuous_right_pad_sec=continuous_right_pad_sec,

        wide_crop_left_pad_sec=wide_crop_left_pad_sec,
        wide_crop_right_pad_sec=wide_crop_right_pad_sec,
        whisper_segment_crop_left_pad_sec=whisper_segment_crop_left_pad_sec,
        whisper_segment_crop_right_pad_sec=whisper_segment_crop_right_pad_sec,
        fallback_to_wide_vad_crop=fallback_to_wide_vad_crop,

        build_speech_only_audit_audio=build_speech_only_audit_audio,
        speech_only_merge_gap_sec=speech_only_merge_gap_sec,
        speech_only_silence_between_segments_sec=speech_only_silence_between_segments_sec,

        enable_speech_filtering=enable_speech_filtering,
        min_clip_duration_sec=min_clip_duration_sec,
        min_total_speech_sec=min_total_speech_sec,
        min_longest_segment_sec=min_longest_segment_sec,
        min_speech_ratio=min_speech_ratio,
        max_speech_ratio=max_speech_ratio,
        min_speech_rms_db=min_speech_rms_db,
        min_speech_peak_db=min_speech_peak_db,

        use_whisper=use_whisper,
        whisper_model_name=whisper_model_name,
        skip_non_english=skip_non_english,
        use_main_whisper_segment_reference=use_main_whisper_segment_reference,
        min_main_whisper_segment_duration_sec=min_main_whisper_segment_duration_sec,
        min_main_whisper_segment_tokens=min_main_whisper_segment_tokens,

        use_flamingo=use_flamingo,
        flamingo_model_id=flamingo_model_id,

        overwrite_audio=overwrite_audio,
    )

    output_jsonl, qwen_wer_skipped_jsonl = build_dfew_mafw_qwen_final_pass(
        intermediate_jsonl=intermediate_jsonl,
        output_root=output_root,
        dataset_name=dataset_name,
        split=split,

        use_text_llm_extractor=use_text_llm_extractor,
        text_llm_model_id=text_llm_model_id,
        use_qwen_speech_wer_agreement=use_qwen_speech_wer_agreement,
        max_qwen_speech_wer=max_qwen_speech_wer,
        min_qwen_speech_sequence_similarity=min_qwen_speech_sequence_similarity,
        min_words_for_wer=min_words_for_wer,
        skip_missing_qwen_speech_for_agreement=skip_missing_qwen_speech_for_agreement,
        skip_wer_for_non_english=skip_wer_for_non_english,
        keep_debug_fields=keep_debug_fields,
    )

    return {
        "intermediate_jsonl": intermediate_jsonl,
        "pass1_skipped_jsonl": pass1_skipped_jsonl,
        "output_jsonl": output_jsonl,
        "qwen_wer_skipped_jsonl": qwen_wer_skipped_jsonl,
    }


# ============================================================
# Example usage
# ============================================================

if __name__ == "__main__":

    # Example 1: DFEW CSV
    # build_video_emotion_audio_timeline(
    #     dataset_name="DFEW",
    #     annotation_csv=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/DFEW/train_set_1.csv"),
    #     video_root=Path("/home/es.aau.dk/yi43jj/emo/AffectGPT/AffectGPT/my_affectgpt/emo_datasets/DFEW"),
    #     output_root=Path("./dfew_validated_audio_timeline_final_final"),
    #     split="train",

    #     video_column_candidates=("video", "video_name", "file", "file_name", "path", "clip", "Video", "File"),
    #     emotion_column_candidates=("emotion", "label", "expression", "category", "Emotion", "Label"),

    #     sr=16000,
    #     max_samples=None,

    #     # Main audio:
    #     # Use the wide crop around the longest reasonable Whisper segment as audio_path.
    #     # If Whisper cannot find a segment, skip instead of falling back to VAD.
    #     main_audio_mode="wide_whisper_segment_crop",
    #     # main_audio_mode="wide_vad_crop",
    #     # main_audio_mode="full_audio",
    #     # main_audio_mode="vad_continuous_crop",

    #     wide_crop_left_pad_sec=0.50,
    #     wide_crop_right_pad_sec=0.50,
    #     whisper_segment_crop_left_pad_sec=0.30,
    #     whisper_segment_crop_right_pad_sec=0.50,
    #     fallback_to_wide_vad_crop=False,

    #     # VAD
    #     vad_threshold=0.30,
    #     min_speech_duration_ms=150,
    #     min_silence_duration_ms=300,
    #     speech_pad_ms=80,

    #     # Continuous crop is the main training audio.
    #     continuous_left_pad_sec=0.05,
    #     continuous_right_pad_sec=0.08,

    #     # Optional audit audio only.
    #     build_speech_only_audit_audio=True,
    #     speech_only_merge_gap_sec=0.10,
    #     speech_only_silence_between_segments_sec=0.08,

    #     # Filtering
    #     enable_speech_filtering=True,
    #     min_clip_duration_sec=0.7,
    #     min_total_speech_sec=0.6,
    #     min_longest_segment_sec=0.35,
    #     min_speech_ratio=0.05,
    #     max_speech_ratio=None,
    #     min_speech_rms_db=-48.0,
    #     min_speech_peak_db=-38.0,

    #     # Pass 1 models
    #     use_whisper=True,
    #     whisper_model_name="large-v3",
    #     skip_non_english=True,

    #     # Use the longest reasonable Whisper segment as the speech reference.
    #     # This helps when a tiny extra utterance appears at the start.
    #     use_main_whisper_segment_reference=True,
    #     min_main_whisper_segment_duration_sec=0.35,
    #     min_main_whisper_segment_tokens=2,

    #     use_flamingo=True,
    #     flamingo_model_id="nvidia/audio-flamingo-next-think-hf",

    #     # Pass 2 model, loaded only after Whisper/Flamingo are removed.
    #     use_text_llm_extractor=True,
    #     text_llm_model_id="Qwen/Qwen2.5-14B-Instruct",
    #     # Skip when Qwen speech extracted from Flamingo raw disagrees with Whisper.
    #     use_qwen_speech_wer_agreement=True,
    #     max_qwen_speech_wer=0.40,
    #     min_qwen_speech_sequence_similarity=0.50,
    #     min_words_for_wer=4,
    #     skip_missing_qwen_speech_for_agreement=True,
    #     skip_wer_for_non_english=True,

    #     overwrite_audio=False,
    # )

    # # Example 2: MAFW TXT rows like: 03747.mp4 anger
    build_video_emotion_audio_timeline(
        dataset_name="MAFW",
        annotation_csv=Path("./MAFW/train.txt"),
        video_root=Path("./MAFW"),
        output_root=Path("./mafw_validated_audio_timeline_final_final"),
        split="train",
    
        video_column_candidates=("video", "video_name", "file", "file_name", "path", "clip", "Video", "File"),
        emotion_column_candidates=("emotion", "label", "expression", "category", "Emotion", "Label"),
    
        sr=16000,
        max_samples=None,
    
        main_audio_mode="wide_whisper_segment_crop",
        wide_crop_left_pad_sec=0.50,
        wide_crop_right_pad_sec=0.50,
        whisper_segment_crop_left_pad_sec=0.30,
        whisper_segment_crop_right_pad_sec=0.50,
        fallback_to_wide_vad_crop=False,
    
        vad_threshold=0.30,
        min_speech_duration_ms=150,
        min_silence_duration_ms=300,
        speech_pad_ms=80,
    
        continuous_left_pad_sec=0.05,
        continuous_right_pad_sec=0.08,
    
        enable_speech_filtering=True,
        min_clip_duration_sec=0.7,
        min_total_speech_sec=0.6,
        min_longest_segment_sec=0.35,
        min_speech_ratio=0.05,
        min_speech_rms_db=-48.0,
        min_speech_peak_db=-38.0,
    
        use_whisper=True,
        whisper_model_name="large-v3",
        skip_non_english=True,
        use_main_whisper_segment_reference=True,
        min_main_whisper_segment_duration_sec=0.35,
        min_main_whisper_segment_tokens=2,
    
        use_flamingo=True,
        flamingo_model_id="nvidia/audio-flamingo-next-think-hf",
    
        use_text_llm_extractor=True,
        text_llm_model_id="Qwen/Qwen2.5-14B-Instruct",
        keep_debug_fields=False,
    
        use_qwen_speech_wer_agreement=True,
        max_qwen_speech_wer=0.40,
        min_qwen_speech_sequence_similarity=0.50,
        min_words_for_wer=4,
        skip_missing_qwen_speech_for_agreement=True,
    
        overwrite_audio=False,
    )
