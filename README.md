# M-TAG for speech emotion recognition

M-TAG fine-tunes Qwen2-Audio or Qwen2.5-Omni to recognize emotion in speech. By default, the model writes one line per utterance. Here’s how it might annotate a short conversation.

```text
[speech] <speaker1>: "Did you hear back?" from <|0.00|>s to <|1.50|>s, [tone] quiet, rising pitch, [emotion] neutral.
[speech] <speaker2>: "I got the job!" from <|1.75|>s to <|3.00|>s, [tone] bright, fast, laughing, [emotion] happiness.
```

[train_mtag.py](train_mtag.py) trains LoRA adapters for both M-TAG and the supervised fine-tuning (SFT) baseline. Two settings are worth understanding first.

- **`TARGET_MODE`** controls what the model writes. Do you want a transcript and a description of the speaker’s tone, or just the emotion and when it occurs?
- **`LOSS_MODE`** controls how the model learns. You can train on the whole answer, give extra weight to specific predictions, or train only on labels and time boundaries.

[First run](#first-run) · [Project layout](#project-layout) · [Target formats](#target-formats) · [Loss modes](#loss-modes) · [Training settings](#training-settings) · [Data preparation](#data-preparation) · [Evaluation](#evaluation) · [GRPO](#grpo)

## First run

Run the commands below from the repository root. If you have raw recordings, start with [data preparation](#data-preparation).

### 1. Set up the environment

Activate a Python 3.10+ environment with CUDA-enabled PyTorch. The CPU tests used the following versions of Transformers and PEFT.

```bash
python -m pip install transformers==4.57.1 peft==0.18.0 accelerate librosa numpy soundfile
```

For 4-bit training, also install `bitsandbytes`.

### 2. Point the trainer at your data

Each line in `data/train.jsonl` describes one audio file. Suppose you saved just the reply above as `data/audio/clip_001.wav`. Its timestamps now start at zero.

```json
{"id":"clip_001","audio_path":"clip_001.wav","target_text":"[speech] <speaker2>: \"I got the job!\" from <|0.00|>s to <|1.25|>s, [tone] bright, fast, laughing, [emotion] happiness."}
```

A **manifest** tells the trainer where to find the annotations and audio. Save this one as `data/train.json`.

```json
[
  {
    "name": "train",
    "jsonl_path": "data/train.jsonl",
    "audio_root": "data/audio"
  }
]
```

Create `data/dev.json` the same way, using a different name and JSONL file for your validation clips. Keep the test set separate if you’ll use validation scores to pick a checkpoint.

The trainer reads `jsonl_path` and `audio_root` relative to the working directory. It looks for `clip_001.wav` under `audio_root`, or beside the JSONL file if you omit `audio_root`.

### 3. Submit the job

[run_mtag_nvidia.sh](scripts/run_mtag_nvidia.sh) requests one A40. Adjust the Slurm account, partition, and GPU type for your cluster, then submit the job.

```bash
mkdir -p logs
export TRAIN_CONFIG="$PWD/data/train.json"
export EVAL_CONFIG="$PWD/data/dev.json"
sbatch scripts/run_mtag_nvidia.sh
```

The examples below reuse those paths. If you skip the exports, the script uses [train_datasets.json](configs/train_datasets.json) and [eval_datasets.json](configs/eval_datasets.json) from the original experiments. Keep only the entries you need. Each entry counts, so the two `MELD_multiple` entries load the same clips twice.

- **No validation set yet?** Run `RUN_DEVSET_EVAL=false sbatch scripts/run_mtag_nvidia.sh`.
- **Using two GPUs?** Run `sbatch --gres=gpu:a40:2 scripts/run_mtag_nvidia.sh`. The script starts one process per visible GPU.

Check the job output in `logs/` for the number of clips loaded and skipped. `missing_media` usually means a path is wrong. `target_conversion_failed` means the trainer couldn’t build the requested answer from the annotation.

## Project layout

The two training commands are `python train_mtag.py` and `python train_grpo.py`. For preprocessing and evaluation, run modules from the project root with `python -m`. For example, `python -m preprocessing.meld.prepare_audio --help` shows the MELD input options.

| Task | Start here |
| --- | --- |
| Choose datasets | [configs/](configs/) holds the train and evaluation manifests, audio model settings and GRPO configuration. |
| Request GPUs | [scripts/](scripts/) contains the Slurm launchers. Start with [run_mtag_nvidia.sh](scripts/run_mtag_nvidia.sh). |
| Prepare a corpus | [preprocessing/](preprocessing/) groups cleaning and tone annotation by corpus. [common/](preprocessing/common/) contains the audio and alignment helpers. |
| Combine clips | [preprocessing/multispan/](preprocessing/multispan/) handles sampling, speaker tags, pauses, overlaps and timestamp shifts. |
| Change training behavior | [training/mtag/](training/mtag/) handles M-TAG and SFT. [training/grpo/](training/grpo/) handles reinforcement learning. |
| Edit prompts and scoring | [shared/](shared/) contains prompts, timestamp handling, metrics and experiment tracking. |
| Evaluate a saved model | [evaluation/](evaluation/) contains the checkpoint, baseline and audio model evaluators. |

## Target formats

Choose a format that fits your annotations. You can reuse the same detailed record for several experiments. A *span* is the stretch of audio between two timestamps.

| `TARGET_MODE` | What the model writes for each utterance |
| --- | --- |
| `speech_timestamp_tone_emotion` (default) | Transcript, time span, description of the speaker’s delivery, and emotion |
| `speech_timestamp_emotion` | Transcript, time span, and emotion |
| `speech_timestamp_sentiment_emotion` | Transcript, time span, sentiment such as `positive`, and emotion such as `happiness`. Requires a `[sentiment]` label. |
| `tone_timestamp_emotion` | Description of the delivery, time span, and emotion. Omits the transcript. |
| `timestamp_emotion` | Time span and emotion only |
| `speech_emotion` | Transcript and emotion only. Works without timestamps. |

For example, `TARGET_MODE=timestamp_emotion` turns the reply into `from <|0.00|>s to <|1.25|>s, [emotion] happiness.` If you have transcripts and timestamps but no tone descriptions, use `speech_timestamp_emotion`. The default format skips recordings with missing speech or tone.

<details>
<summary>Emotion labels and prompt overrides</summary>

The emotion loss compares `anger`, `disgust`, `excitement`, `fear`, `frustration`, `happiness`, `neutral`, `sadness`, and `surprise`. The [label map](training/mtag/config.py) and [target conversion](training/mtag/annotations.py) determine which of these appear in the training answers. For example, `joy`, `happy`, and `excitement` all become `happiness`.

Each mode has a [system and user prompt](shared/prompts.py). To override one, use the mode name in uppercase followed by `_SYSTEM_PROMPT` or `_USER_PROMPT`. For example, set `SPEECH_EMOTION_USER_PROMPT` to change what you ask the model in `speech_emotion` mode.

</details>

## Loss modes

SFT trains on every token in the answer, including any labels and timestamps. M-TAG adds two auxiliary losses.

- **Emotion.** At each `[emotion]` tag, the trainer compares the model’s scores for the first token of each supported label. In our example, the correct choice for the reply is `happiness`.
- **Timestamp.** The trainer scores the start and end tokens separately. You can give one boundary more weight than the other.

| `LOSS_MODE` | What contributes to the loss |
| --- | --- |
| `sft_emotion_timestamp` (default) | The whole answer, plus separate emotion and timestamp losses. This is the full M-TAG setup. |
| `sft` | The whole answer. Use this as the SFT baseline. |
| `sft_emotion` | The whole answer, with extra supervision on emotion labels |
| `sft_timestamp` | The whole answer, with extra supervision on start and end times |
| `emotion_timestamp` | Emotion labels and time boundaries only |
| `emotion` | Only the choice of emotion at each label position |
| `timestamp` | Only the start and end tokens |

Changing `LOSS_MODE` leaves the output format alone. For example, `sft` still trains the model to write timestamps if they’re in the answer. To compare SFT with M-TAG, submit these two jobs with the same data and target format.

```bash
LOSS_MODE=sft sbatch scripts/run_mtag_nvidia.sh
LOSS_MODE=sft_emotion_timestamp sbatch scripts/run_mtag_nvidia.sh
```

**No timestamps in your data?** Pair `speech_emotion` with `sft`, `sft_emotion`, or `emotion`. Changing only `TARGET_MODE` leaves the batch file’s timestamp loss enabled, which the trainer rejects.

```bash
TARGET_MODE=speech_emotion LOSS_MODE=sft_emotion sbatch scripts/run_mtag_nvidia.sh
```

**Running without SFT?** The default schedule gives both auxiliary losses zero weight for the first two epochs. That leaves no learning signal for `emotion`, `timestamp`, or `emotion_timestamp` during that time. To train on labels and boundaries at full weight from the first step, run this job.

```bash
LOSS_MODE=emotion_timestamp \
MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS=0 \
MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS=0 \
sbatch scripts/run_mtag_nvidia.sh
```

<details>
<summary>Loss aliases and defaults when running Python directly</summary>

`sft_only`, `emotion_only`, and `timestamp_only` are aliases for `sft`, `emotion`, and `timestamp`. The aliases `default`, `all`, and `full` choose `sft_emotion` for `speech_emotion` and `sft_emotion_timestamp` for every other target format.

Without environment overrides, `python train_mtag.py` uses `speech_emotion`, `sft_emotion`, `llm_only`, and four gradient accumulation steps. The defaults elsewhere in this guide come from the batch file.

</details>

## Training settings

The defaults below come from [run_mtag_nvidia.sh](scripts/run_mtag_nvidia.sh). In `export LEARNING_RATE="${LEARNING_RATE:-1e-4}"`, the value after `:-` is the default. Change it in the file or override it for one job. This example trains Omni 3B for ten epochs at half the usual learning rate.

```bash
BACKBONE=qwen2.5-omni-3b NUM_TRAIN_EPOCHS=10 LEARNING_RATE=5e-5 sbatch scripts/run_mtag_nvidia.sh
```

### Model and batch size

| Setting | Default | What it controls |
| --- | --- | --- |
| `BACKBONE` | `qwen2-audio` | Loads Qwen2-Audio-7B-Instruct. Choose `qwen2.5-omni-3b` or `qwen2.5-omni-7b` to use the Omni Thinker for audio-to-text generation. |
| `MODEL_ID` | Chosen by `BACKBONE` | Set a local model directory or Hugging Face model ID. Keep `BACKBONE` consistent with the model. |
| `LORA_PLACEMENT` | `llm_audio_encoder` | Apply LoRA to the language model and audio encoder. `llm_only` limits LoRA to the language model. |
| `TRAIN_MULTI_MODAL_PROJECTOR` | `true` | Train the layer that maps audio features into the language model. This is separate from LoRA placement. |
| `LEARNING_RATE` | `1e-4` | Peak learning rate. The default schedule warms up for 3% of training and then follows a cosine decay. |
| `NUM_TRAIN_EPOCHS` | `40` | Number of passes through the training set |
| `MAX_STEPS` | `-1` | A positive value stops training after that many optimizer updates and overrides the epoch count. |
| `PER_DEVICE_TRAIN_BATCH_SIZE` | `1` | Clips per GPU in one forward pass |
| `GRADIENT_ACCUMULATION_STEPS` | `8` | Number of batches to accumulate before updating the model |
| `BF16` | `true` | Use bfloat16 for training. Set to `false` for float16. |
| `USE_4BIT` | `false` | Load the base model in 4-bit precision to reduce GPU memory use. |
| `SEED` | `42` | Seeds sampling and model initialization |

With the defaults, one GPU processes 8 clips per optimizer update. Two GPUs process 16. To keep the effective batch size at 8 when switching to two GPUs, set `GRADIENT_ACCUMULATION_STEPS=4`.

### Loss weights and timing

With the default M-TAG settings, the first two epochs train on SFT alone. Over the next five epochs, the emotion weight rises from `0.5` to `1.0` and each timestamp weight rises from `0.25` to `1.0`. This applies even to clips with just one utterance.

The [trainer](training/mtag/trainer.py) averages SFT over answer tokens. For each auxiliary loss, it adds up the contributions from all spans in a clip and then averages across clips. A clip with three utterances therefore contributes three emotion terms.

| Setting | Default | What to change |
| --- | --- | --- |
| `SFT_LOSS_WEIGHT` | `1.0` | Scales the loss over the full answer throughout training. |
| `EMOTION_LOSS_WEIGHT` | `1.0` | Sets the final weight for emotion classification. |
| `TIMESTAMP_LOSS_WEIGHT` | `1.0` | Sets the final weight for **each** boundary. Override `START_TIMESTAMP_LOSS_WEIGHT` or `END_TIMESTAMP_LOSS_WEIGHT` to favor one. |
| `MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS` | `2` | How long to wait before using either auxiliary loss on the full dataset |
| `MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS` | `5` | How long to increase the weights linearly. Set to `0` to use the final weights as soon as the wait ends. |
| `TIMESTAMP_DISTANCE_COEFF_ENABLED` | `false` | Give larger timing errors more weight. With the default schedule, this takes effect after the ramp. |

<details>
<summary>Starting with single-utterance clips</summary>

Set `SINGLE_SPAN_DATASET_WARMUP_EPOCHS` above its default of `0` to train on single-span clips first. The loader repeats those clips to keep the epoch length unchanged. If none are available, it uses the full dataset.

During this first phase, `VANILLA_SFT_WARMUP_EPOCHS` sets the initial delay for both auxiliary losses (default `3`). Override `EMOTION_LOSS_WARMUP_EPOCHS` and `TIMESTAMP_LOSS_WARMUP_EPOCHS` separately if needed. After its delay, the emotion weight rises from `EMOTION_SINGLE_SPAN_INITIAL_WEIGHT` (`0.25`) to the configured weight. The timestamp weights turn on at their configured values.

Once the full dataset starts, the two `MULTI_SPAN_AUX_LOSS_*` timers start from zero. The ramp begins at `EMOTION_MULTI_SPAN_INITIAL_WEIGHT` (`0.5`) and `TIMESTAMP_MULTI_SPAN_INITIAL_WEIGHT` (`0.25`), capped at the final weights.

</details>

### Modality masking

“I got the job!” could sound excited or relieved. To encourage the model to listen for that difference, M-TAG sometimes hides the transcript or tone description when predicting emotion. The audio stays available. SFT always uses the unmasked input.

Once the emotion loss is active, here’s what to expect for 100 clips that have both speech and tone.

| Approximate number of clips | What the model can use to predict emotion |
| --- | --- |
| 30 | Audio, transcript, and tone |
| 35 | Audio and transcript |
| 35 | Audio alone |

<details>
<summary>How to change the masking probabilities</summary>

- `MODALITY_MASK_PROBABILITY=0.70` selects 70% of eligible clips. Set it to `0` to disable random masking for the emotion loss. `MODALITY_MASK_START_EPOCH=0` allows masking as soon as the emotion loss is active.
- Of the selected clips, `MODALITY_MASK_TONE_ONLY_PROBABILITY=0.5` hides tone for half and `MODALITY_MASK_TONE_SPEECH_PROBABILITY=0.5` hides both fields for the rest. The two values must add up to 1. Keep `MODALITY_MASK_TONE_AUDIO_PROBABILITY=0`.
- In sentiment mode, sentiment takes the place of tone. If a clip has only one text field, masking hides that field.

Timestamp prediction reuses the masked input when both losses select the same clip. Otherwise it hides any available transcript and tone or sentiment, even when random emotion masking is off.

</details>

### Audio and data loading

<details>
<summary>Choosing the recording, target field, clip length, and timestamp spacing</summary>

- `TARGET_TEXT_FIELD=auto` checks `final_target_text`, `target_text`, `pseudo_target`, then `text`. To select a specific field, use `target_text` or `alternative_original_timeline_target`.
- `AUDIO_PATH_MODE=json_audio_path` tries `audio_path_used_for_target` and `audio_path` first. `original_audio_path` prefers `original_audio_path` and `source_wav`. If a clip was trimmed, make sure the timestamps refer to the audio you select. A manifest entry can override this with `audio_path_mode`.
- The loader converts audio to 16 kHz mono and keeps the first 30 seconds (`MAX_SECONDS`). `TIMESTAMP_STEP=0.25` rounds times to the nearest quarter second. Keep both values the same when reloading an adapter.
- `AUGMENT_EDGE_AUDIO=true` adds random silence or noise at the edges of training clips and shifts timestamps to match. It’s off by default.
- `DATALOADER_NUM_WORKERS=4` controls the number of loading processes per training process. Set it to `0` to debug loading errors in the training process. `DATALOADER_PIN_MEMORY=false` leaves host memory unpinned.
- `DDP_FIND_UNUSED_PARAMETERS=true` lets PyTorch check which parameters received gradients during distributed training.

</details>

### Logs and Weights & Biases

`LOGGING_STEPS=10` logs training statistics every ten optimizer updates. To enable W&B, install `wandb`, supply `WANDB_API_KEY` through the job environment, and change `REPORT_TO` from `none` to `wandb`. A blank or missing key skips tracking.

```bash
REPORT_TO=wandb WANDB_PROJECT=emote-mtag WANDB_RUN_NAME=full-mtag sbatch scripts/run_mtag_nvidia.sh
```

Set `WANDB_ENTITY` to log to a team and `WANDB_DIR` to change the local log directory. `WANDB_MODE` accepts `online`, `offline`, or `disabled`.

## Data preparation

Start with the recordings and transcripts for your corpus. The first step locates the speech and writes cleaned audio clips. The second adds a description of how each line sounds. For IEMOCAP and MELD, the training target keeps the original transcript and emotion label. Qwen uses that label when checking the tone description.

| Corpus | Prepare the recordings | Add tone and emotion annotations |
| --- | --- | --- |
| IEMOCAP | [Check speaker boundaries and transcripts](preprocessing/iemocap/prepare_audio.py) | [Annotate the cleaned utterances](preprocessing/iemocap/annotate_tone.py) |
| MELD | [Locate speech and align it with dialogue text](preprocessing/meld/prepare_audio.py) | [Annotate the selected clips](preprocessing/meld/annotate_tone.py) |
| MAFW / DFEW | [Extract speech from video](preprocessing/mafw_dfew/prepare_audio.py) | [Check transcripts and annotate delivery](preprocessing/mafw_dfew/annotate_tone.py) |
| EmoV-DB | [prepare_emovdb.py](preprocessing/prepare_emovdb.py) | Same script |
| MER | [prepare_mer.py](preprocessing/prepare_mer.py) | Same script |

### IEMOCAP and MELD

For IEMOCAP, place `IEMOCAP/IEMOCAP_full_release` under the repository root or pass its location to `--iemocap-root` in the first command.

```bash
python -m preprocessing.iemocap.prepare_audio --split train
python -m preprocessing.iemocap.annotate_tone --split train
```

Training uses Sessions 1–4. To prepare Session 5, use `--split test` in both commands. Use `--split all` for a combined file. Older files named `train` may include Session 5, so check the IDs before using them for training.

The second command writes `iemocap_final_Gold/iemocap_train_GOLD_tone.jsonl`. Use that file as `jsonl_path` in your training manifest. If the stored audio paths already start with `iemocap_final_Gold/`, set `audio_root` to `"."`.

For MELD, the default training paths are `MELD/MELD.Raw/train_sent_emo.csv` and `MELD/MELD.Raw/train_splits/`. If you change `--media-root`, point it at just one split. MELD reuses clip names across splits.

```bash
python -m preprocessing.meld.prepare_audio --split train
python -m preprocessing.meld.annotate_tone --split train --qwen-batch-size 14 --skip-original-audio --timing
```

By default, Qwen processes one clip at a time. Increase `--qwen-batch-size` if you have GPU memory to spare. Failed batches retry one clip at a time. `--skip-original-audio` saves a second Flamingo pass that only adds debugging information. `--timing` prints elapsed time for each stage.

**For MAFW and DFEW**, the audio example currently selects 15 DFEW clips and the tone example expects MAFW. Set the same corpus, split, and output directory in both scripts. Use `max_samples=None` for the full split.

### Combine several utterances in one recording

The [multi-utterance builder](preprocessing/multispan/build.py) combines annotated clips, shifts their timestamps and assigns speaker numbers within each new recording. For MELD, pass the annotation debug file so two lines spoken by the same character get the same tag.

```bash
python -m preprocessing.multispan.build \
  --input MELD_GOLD_train_final_tone/meld_hybrid_pause_aware_audio_timeline.jsonl \
  --speaker-metadata MELD_GOLD_train_final_tone/meld_tone_annotation_debug.jsonl \
  --split train --mode overlap --output data/meld_multiple/train.jsonl
```

Use `data/meld_multiple/train.jsonl` as `jsonl_path` and `data/meld_multiple` as `audio_root`. Each row includes the source IDs and the length of each overlap or pause. If the input contains several splits, run the command separately for each split with a different output path.

| What you want to change | Options |
| --- | --- |
| How many clips to combine | `--lengths 2 3 --weights 0.6 0.4` favors pairs over triples. Use `--lengths 2` for pairs only. |
| How much speech overlaps | `--overlap 0.5 1.5` starts the next clip 0.5–1.5 seconds before the previous one ends. The default minimum clip length is 2.5 seconds. |
| How long to pause between speakers | Use `--mode concat --gap 0.4 1.5` with `--silence-debug meld_train_final_GOLD/meld_final_audio_debug.jsonl` to sample quiet intervals from the same split. `--gap-source synthetic` inserts silence or faint noise instead. This is the default for EmoV-DB. |
| Which emotions follow each other | `--lengths 2 --order neutral happy` selects pairs in that order. Use the labels in your file. Repeat `--order` for more sequences, or use `--transition` to constrain adjacent labels in longer recordings. |
| How often clips can appear | By default, each source row is used at most once. `--count 500` allows reuse across recordings and aims for 500 examples per dataset and split. |
| Reproducibility and duration | `--seed 42` and `--max-duration 30` are the defaults. The duration limit applies to the finished recording in seconds. |

### Inspect the acoustics of a single utterance

To compare a tone description with the recording, run [extract_acoustic_features.py](preprocessing/extract_acoustic_features.py) on the single-utterance annotations. It measures pitch, loudness, rhythm, voice quality and spectral shape over the whole clip. The output is a separate analysis file. Training still uses the annotated JSONL.

```bash
python -m pip install praat-parselmouth scipy tqdm
python -m preprocessing.extract_acoustic_features \
  --input iemocap_final_Gold/iemocap_train_GOLD_tone.jsonl \
  --output data/iemocap_acoustics.jsonl
```

Add `--phonetic-alignment` for word and phone timestamps. This requires Montreal Forced Aligner and its dictionary and acoustic model. The defaults are `english_us_mfa` and `english_mfa`. Use `--help` to change them or select different input fields.

<details>
<summary>Preprocessing dependencies, test splits, and dataset utilities</summary>

Depending on the corpus, the scripts use FFmpeg for media conversion, Silero VAD for speech detection, Whisper or WhisperX for transcription and alignment, Praat-Parselmouth for acoustic features, and Audio Flamingo and Qwen for annotation.

[mer_dataset.py](preprocessing/loaders/mer_dataset.py) and [ravdess_dataset.py](preprocessing/loaders/ravdess_dataset.py) provide standalone dataset loaders. The MER loaders use pandas to read Track 1 labels. Video loading also needs Decord and torchvision.

To reserve IEMOCAP Session 05 for testing and normalize the labels in the test file, run these commands on a JSONL file containing all sessions.

```bash
python -m preprocessing.iemocap.split data/iemocap.jsonl data/train.jsonl data/test.jsonl
python -m preprocessing.normalize_emotion_labels data/test.jsonl data/test_normalized.jsonl
```

The [IEMOCAP](preprocessing/iemocap/clean_test_audio.py) and [MELD](preprocessing/meld/clean_test_audio.py) test cleaners locate speech and write timestamped records. Run `python -m preprocessing.iemocap.clean_test_audio --help` or `python -m preprocessing.meld.clean_test_audio --help` to see the input paths.

You can list several datasets in one manifest. If you also need a single JSONL file, [join_datasets.py](preprocessing/join_datasets.py) rewrites their `audio_path` values relative to a common directory.

```bash
python -m preprocessing.join_datasets --manifest data/train.json --audio-root data \
  --output data/combined.jsonl --output-config data/combined.json
```

</details>

## Evaluation

The trainer generates answers on the validation set every 500 updates (`EVAL_EVERY_N_STEPS`). To get a score before training starts, set `RUN_INITIAL_EVAL=true`. For a quick check, limit each dataset with `EVAL_MAX_SAMPLES_PER_DATASET=20`. The default is all clips, one at a time per GPU (`PER_DEVICE_EVAL_BATCH_SIZE=1`).

If answers stop mid-sentence, check `EVAL_MAX_NEW_TOKENS` (120). For longer clips, the trainer increases the limit based on the reference length and `GEN_TOKENS_PER_TARGET_SEGMENT` (90), up to `EVAL_MAX_NEW_TOKENS_CAP` (512).

### Where to find your results

The default `OUTPUT_DIR` is `$WORK/checkpoints/<backbone>-<job-id>`. `WORK` defaults to the repository root.

| Inside `OUTPUT_DIR` | What you’ll find |
| --- | --- |
| `devset_eval/predictions/` | Individual predictions and reference answers |
| `devset_eval/summaries/` | Scores by dataset and per-emotion results |
| `checkpoint-<step>/` | Trainer state for resuming a run. `SAVE_STEPS=1000` saves every 1,000 updates and the trainer keeps up to six regular checkpoints. |
| `best_checkpoint/` | The best adapter and processor if `SAVE_BEST_CHECKPOINT=true` |
| Top level | Final adapter and processor after training finishes |

`BEST_CHECKPOINT_METRIC` defaults to `single_span_emotion_accuracy`. For recordings with several utterances, try `multi_span_emotion_segment_f1`. For timing, use `timestamp_mean_iou`, which measures how closely predicted spans overlap the reference spans. Pick a metric that appears in your validation summary.

To resume, point `CHECKPOINT` at a numbered checkpoint and keep the original model and training settings.

```bash
CHECKPOINT=checkpoints/qwen2-audio-12345/checkpoint-1000 sbatch scripts/run_mtag_nvidia.sh
```

### Compare a saved adapter with the base model

For Qwen2-Audio, run [checkpoints.py](evaluation/checkpoints.py) on a GPU. Replace the example directory with your own.

```bash
python -m evaluation.checkpoints --checkpoints base checkpoints/qwen2-audio-12345 \
  --eval_config data/dev.json
```

This evaluator has its own prompt for speech, timestamps, tone, and emotion. Pass `--system_prompt` and `--user_prompt` to reproduce the prompts from training. For Omni, use the validation results from the trainer.

[baselines.py](evaluation/baselines.py) compares emotion predictions across models. For structured answers and timing scores, edit [eval_audio_models_config.json](configs/eval_audio_models_config.json) and run `python -m evaluation.audio_models --config configs/eval_audio_models_config.json`.

## GRPO

You can continue training a Qwen2-Audio adapter with [Group Relative Policy Optimization](training/grpo/train.py). GRPO samples several answers for each recording, scores them, and learns from the differences within the group. Depending on the target, the scores cover format, timing, emotion, transcript accuracy, tone, and sentiment.

1. Copy [grpo_lumi.yaml](configs/grpo_lumi.yaml) to `configs/grpo.yaml`. Set `model.sft_checkpoint_dir` and `model.processor_dir` to the final adapter and processor directories. They can both point to the same completed run.
2. Set `model.output_dir`, `data.train_config`, and `eval.config_path`. Replace `$WORK` in the paths or export it before starting the job.
3. Match `sft.target_mode` to the adapter. GRPO defaults to `speech_emotion`. For the default M-TAG run, add the following top-level section to your copy.

```yaml
sft:
  target_mode: speech_timestamp_tone_emotion
```

If you used custom prompts, copy them into `sft.system_prompt` and `sft.user_prompt`. These take precedence over the prompt environment variables.

Install `PyYAML` and, for tone scoring, `sentence-transformers`. Run the following on a GPU.

```bash
python train_grpo.py --config configs/grpo.yaml
```

`training.num_generations_per_gpu` sets how many answers each GPU generates per clip. You need at least two answers across all GPUs. Adjust the weights under `rewards` to give more credit for the predictions you care about. With `kl.use_kl_penalty=true`, the trainer also loads a frozen reference model. `kl.beta` controls how strongly it penalizes changes from that model.

<details>
<summary>Optional LUMI launchers</summary>

[run_mtag_lumi.sh](scripts/run_mtag_lumi.sh) and [run_grpo_lumi.sh](scripts/run_grpo_lumi.sh) are available for eight-GPU jobs on LUMI. Update the account, container and environment paths before submitting. The M-TAG launcher has its own prompts and loss schedule. Use `GRPO_CONFIG=configs/grpo.yaml sbatch scripts/run_grpo_lumi.sh` to submit your GRPO configuration.

</details>

## Tests

Run `python -m pytest -q tests/` from the repository root with the training dependencies, `pytest` and `PyYAML` installed. Install pandas, Pillow and `praat-parselmouth` for the full set of data tests. The model tests use small, randomly initialized models and don’t download pretrained weights.
