# Training Emo-TAG

[Quick start](../README.md#quick-start) · [Data preparation](data_preparation.md) · [Evaluation](evaluation.md) · [GRPO](grpo.md)

[train_mtag.py](../train_mtag.py) trains LoRA adapters for M-TAG and for standard supervised fine-tuning (SFT). To compare the two, keep the recordings and `TARGET_MODE` fixed and change `LOSS_MODE`.

[Launcher defaults](#launcher-defaults) · [Target formats](#target-formats) · [Loss modes](#loss-modes) · [Training settings](#training-settings) · [Paper settings](#paper-settings) · [Troubleshooting](#troubleshooting)

## Launcher defaults

Run these commands from the repository root with the [training environment](../README.md#quick-start) active. The examples assume you have set `TRAIN_CONFIG` and `EVAL_CONFIG` to your [manifests](data_preparation.md#annotations-and-manifests). If you only have training clips, run `export RUN_DEVSET_EVAL=false` first.

The [NVIDIA launcher](../scripts/run_mtag_nvidia.sh) sets environment variables before it starts Python. For example, `LEARNING_RATE="${LEARNING_RATE:-1e-4}"` uses `1e-4` unless you supply a value. This example trains Omni 3B for ten epochs at half that learning rate.

```bash
BACKBONE=qwen2.5-omni-3b NUM_TRAIN_EPOCHS=10 LEARNING_RATE=5e-5 sbatch scripts/run_mtag_nvidia.sh
```

The launcher starts one process per visible GPU. To use two A40s on Slurm, change the GPU request.

```bash
sbatch --gres=gpu:a40:2 scripts/run_mtag_nvidia.sh
```

If you already have a GPU, you can use the same settings without Slurm.

```bash
CUDA_VISIBLE_DEVICES=0 OUTPUT_DIR="$PWD/checkpoints/local-run-1" bash scripts/run_mtag_nvidia.sh
```

Use a fresh `OUTPUT_DIR` for each local run. Without a Slurm job ID the launcher uses `local` in the directory name.

If you run `python train_mtag.py` directly, [config.py](../training/mtag/config.py) supplies different defaults. The tables below use the launcher settings unless stated otherwise.

| Setting | NVIDIA launcher | Python entry point |
| --- | --- | --- |
| `TARGET_MODE` | `speech_timestamp_tone_emotion` | `speech_emotion` |
| `LOSS_MODE` | `sft_emotion_timestamp` | `sft_emotion` with the default target |
| `LORA_PLACEMENT` | `llm_audio_encoder` | `llm_only` |
| `GRADIENT_ACCUMULATION_STEPS` | `8` | `4` |
| `DATALOADER_NUM_WORKERS` | `4` | `0` |
| `OUTPUT_DIR` | `$WORK/checkpoints/<backbone>-<job-id>` | `$WORK/checkpoints/qwen2_lora_multiple` |
| `REPORT_TO` | `none` | `wandb` if an API key is present and W&B is enabled, otherwise `none` |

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

Here’s the same utterance in the default format and in `timestamp_emotion` mode.

```text
[speech] <speaker2>: "I got the job!" from <|0.00|>s to <|1.25|>s, [tone] bright, fast, laughing, [emotion] happiness.
from <|0.00|>s to <|1.25|>s, [emotion] happiness.
```

If you have transcripts and timestamps but no tone descriptions, use `speech_timestamp_emotion`. The default format skips recordings with missing speech or tone.

### Emotion labels and prompt overrides

The emotion loss compares `anger`, `disgust`, `excitement`, `fear`, `frustration`, `happiness`, `neutral`, `sadness`, and `surprise`. The [label map](../training/mtag/config.py) and [target conversion](../training/mtag/annotations.py) determine which of these appear in the training answers. For example, `joy`, `happy`, and `excitement` all become `happiness`.

Each mode has a [system and user prompt](../shared/prompts.py). To override one, use the mode name in uppercase followed by `_SYSTEM_PROMPT` or `_USER_PROMPT`. For example, set `SPEECH_EMOTION_USER_PROMPT` to change what you ask the model in `speech_emotion` mode.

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

### Loss aliases

`sft_only`, `emotion_only`, and `timestamp_only` are aliases for `sft`, `emotion`, and `timestamp`. The aliases `default`, `all`, and `full` choose `sft_emotion` for `speech_emotion` and `sft_emotion_timestamp` for every other target format.

## Training settings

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

The [trainer](../training/mtag/trainer.py) averages SFT over answer tokens. For each auxiliary loss, it adds up the contributions from all spans in a clip and then averages across clips. A clip with three utterances therefore contributes three emotion terms.

| Setting | Default | What to change |
| --- | --- | --- |
| `SFT_LOSS_WEIGHT` | `1.0` | Scales the loss over the full answer throughout training. |
| `EMOTION_LOSS_WEIGHT` | `1.0` | Sets the final weight for emotion classification. |
| `TIMESTAMP_LOSS_WEIGHT` | `1.0` | Sets the final weight for **each** boundary. Override `START_TIMESTAMP_LOSS_WEIGHT` or `END_TIMESTAMP_LOSS_WEIGHT` to favor one. |
| `MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS` | `2` | How long to wait before using either auxiliary loss on the full dataset |
| `MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS` | `5` | How long to increase the weights linearly. Set to `0` to use the final weights as soon as the wait ends. |
| `TIMESTAMP_DISTANCE_COEFF_ENABLED` | `false` | Give larger timing errors more weight. With the default schedule, this takes effect after the ramp. |

#### Starting with single-utterance clips

Set `SINGLE_SPAN_DATASET_WARMUP_EPOCHS` above its default of `0` to train on single-span clips first. The loader repeats those clips to keep the epoch length unchanged. If none are available, it uses the full dataset.

During this first phase, `VANILLA_SFT_WARMUP_EPOCHS` sets the initial delay for both auxiliary losses (default `3`). Override `EMOTION_LOSS_WARMUP_EPOCHS` and `TIMESTAMP_LOSS_WARMUP_EPOCHS` separately if needed. After its delay, the emotion weight rises from `EMOTION_SINGLE_SPAN_INITIAL_WEIGHT` (`0.25`) to the configured weight. The timestamp weights turn on at their configured values.

Once the full dataset starts, the two `MULTI_SPAN_AUX_LOSS_*` timers start from zero. The ramp begins at `EMOTION_MULTI_SPAN_INITIAL_WEIGHT` (`0.5`) and `TIMESTAMP_MULTI_SPAN_INITIAL_WEIGHT` (`0.25`), capped at the final weights.

### Modality masking

“I got the job!” could sound excited or relieved. To encourage the model to listen for that difference, M-TAG sometimes hides the transcript or tone description when predicting emotion. The audio stays available. SFT always uses the unmasked input.

Once the emotion loss is active, here’s what to expect for 100 clips that have both speech and tone.

| Approximate number of clips | What the model can use to predict emotion |
| --- | --- |
| 30 | Audio, transcript, and tone |
| 35 | Audio and transcript |
| 35 | Audio alone |

#### How to change the masking probabilities

- `MODALITY_MASK_PROBABILITY=0.70` selects 70% of eligible clips. Set it to `0` to disable random masking for the emotion loss. `MODALITY_MASK_START_EPOCH=0` allows masking as soon as the emotion loss is active.
- Of the selected clips, `MODALITY_MASK_TONE_ONLY_PROBABILITY=0.5` hides tone for half and `MODALITY_MASK_TONE_SPEECH_PROBABILITY=0.5` hides both fields for the rest. The two values must add up to 1. Keep `MODALITY_MASK_TONE_AUDIO_PROBABILITY=0`.
- In sentiment mode, sentiment takes the place of tone. If a clip has only one text field, masking hides that field.

Timestamp prediction reuses the masked input when both losses select the same clip. Otherwise it hides any available transcript and tone or sentiment, even when random emotion masking is off.

### Audio and data loading

- `TARGET_TEXT_FIELD=auto` checks `final_target_text`, `target_text`, `pseudo_target`, then `text`. To select a specific field, use `target_text` or `alternative_original_timeline_target`.
- `AUDIO_PATH_MODE=json_audio_path` tries `audio_path_used_for_target` and `audio_path` first. `original_audio_path` prefers `original_audio_path` and `source_wav`. If a clip was trimmed, make sure the timestamps refer to the audio you select. A manifest entry can override this with `audio_path_mode`.
- The loader converts audio to 16 kHz mono and keeps the first 30 seconds (`MAX_SECONDS`). `TIMESTAMP_STEP=0.25` rounds times to the nearest quarter second. Keep both values the same when reloading an adapter.
- `AUGMENT_EDGE_AUDIO=true` adds random silence or noise at the edges of training clips and shifts timestamps to match. It’s off by default.
- `DATALOADER_NUM_WORKERS=4` controls the number of loading processes per training process. Set it to `0` to debug loading errors in the training process. `DATALOADER_PIN_MEMORY=false` leaves host memory unpinned.
- `DDP_FIND_UNUSED_PARAMETERS=true` lets PyTorch check which parameters received gradients during distributed training.

### Logs and Weights & Biases

`LOGGING_STEPS=10` logs training statistics every ten optimizer updates. To enable W&B, install `wandb`, supply `WANDB_API_KEY` through the job environment, and change `REPORT_TO` from `none` to `wandb`. A blank or missing key skips tracking.

```bash
REPORT_TO=wandb WANDB_PROJECT=emote-mtag WANDB_RUN_NAME=full-mtag sbatch scripts/run_mtag_nvidia.sh
```

Set `WANDB_ENTITY` to log to a team and `WANDB_DIR` to change the local log directory. `WANDB_MODE` accepts `online`, `offline`, or `disabled`.

## Paper settings

The [paper’s training schedule](https://abdohelmy.github.io/Emo-TAG-Website/method.html#method) starts with single utterances, introduces masking, then adds recordings with several utterances. The launcher starts with the full dataset. These differences matter if you’re comparing a run with the reported results.

| Setting | Launcher on one GPU | Paper |
| --- | --- | --- |
| Epochs and peak learning rate | 40 at `1e-4` | 50 at `1e-5` |
| Effective batch size | 8 | 48 |
| First multi-span epoch | 1 | 13 |
| Final weights for emotion, start and end | 1, 1, 1 | 1.5, 0.25, 0.25 |
| Emotion masking probability | 70% | 100% after two epochs |
| Among masked clips, hide tone only / tone and speech | 50% / 50% | 60% / 40% |
| Distance weighting and edge augmentation | Both off | Both on |

## Troubleshooting

| What you see | What to check |
| --- | --- |
| `missing_media` | Resolve `audio_path` under `audio_root`. A prefix like `data/audio` in both paths points to the wrong file. |
| `target_conversion_failed` | Check that every utterance has the fields your target needs. Try `speech_timestamp_emotion` if you have no tone labels. |
| `timestamp_emotion_count_mismatch` | Check each utterance for one emotion and a start and end time. |
| An error about timestamp loss | `speech_emotion` has no time boundaries. Use `sft`, `emotion` or `sft_emotion`. |
| Zero emotion or timestamp weight | Check the [loss schedule](#loss-weights-and-timing), especially for short runs. |
| No validation results | Check the dev manifest and `RUN_DEVSET_EVAL`. Lower `EVAL_EVERY_N_STEPS` below the length of the run or set `RUN_INITIAL_EVAL=true`. |
| CUDA runs out of memory | Reduce the per-device batch size if it’s above 1. At batch size 1, try `qwen2.5-omni-3b` or install `bitsandbytes` and set `USE_4BIT=true`. |

## Project layout

The training entry points are [train_mtag.py](../train_mtag.py) and [train_grpo.py](../train_grpo.py). For preprocessing and evaluation, run modules from the project root with `python -m`. For example, `python -m preprocessing.meld.prepare_audio --help` shows the MELD input options.

| Task | Start here |
| --- | --- |
| Choose datasets | [configs/](../configs/) holds the train and evaluation manifests, audio model settings and GRPO configuration. |
| Request GPUs | [scripts/](../scripts/) contains the Slurm launchers. Start with [run_mtag_nvidia.sh](../scripts/run_mtag_nvidia.sh). |
| Prepare a corpus | [preprocessing/](../preprocessing/) groups cleaning and tone annotation by corpus. [common/](../preprocessing/common/) contains the audio and alignment helpers. |
| Combine clips | [preprocessing/multispan/](../preprocessing/multispan/) handles sampling, speaker tags, pauses, overlaps and timestamp shifts. |
| Change training behavior | [training/mtag/](../training/mtag/) handles M-TAG and SFT. [training/grpo/](../training/grpo/) handles reinforcement learning. |
| Edit prompts and scoring | [shared/](../shared/) contains prompts, timestamp handling, metrics and experiment tracking. |
| Evaluate a saved model | [evaluation/](../evaluation/) contains the checkpoint, baseline and audio model evaluators. |

On LUMI, edit the account, container and environment paths in [run_mtag_lumi.sh](../scripts/run_mtag_lumi.sh). This eight-GPU launcher has its own prompts and loss schedule.

## Tests

Run `python -m pytest -q tests/` from the repository root with the training dependencies, `pytest` and `PyYAML` installed. Install pandas, Pillow and `praat-parselmouth` for the full set of data tests. The model tests use small, randomly initialized models and don’t download pretrained weights.
