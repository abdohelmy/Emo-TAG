# Finding Emotions Where They Belong: Rethinking Audio Emotion Recognition through Masked Temporal Affective Grounding

Abdelrahman Mohamed · Lars Kai Hansen · Zheng-Hua Tan

[Paper](https://arxiv.org/abs/2609.32804) · [Project website](https://abdohelmy.github.io/projects/emo-tag/) · [Hugging Face checkpoints](#checkpoints) · [Audio examples](https://abdohelmy.github.io/projects/emo-tag/#listen) · [Results](#results) · [Citation](#citation)

This is the official implementation of **Emo-TAG**. For each utterance in a recording, the model marks when it starts and ends, transcribes the speaker’s words, and describes their tone and emotion. Here’s how it could annotate a short exchange.

```text
[speech] <speaker1>: "Did you hear back?" from <|0.00|>s to <|1.50|>s, [tone] quiet, rising pitch, [emotion] neutral.
[speech] <speaker2>: "I got the job!" from <|1.75|>s to <|3.00|>s, [tone] bright, fast, laughing, [emotion] happiness.
```

“I got the job!” might sound excited or relieved. Once the model has written “bright, fast, laughing,” it can guess the emotion from its own description. **Masked Temporal Affective Grounding (M-TAG)** trains the model to listen for cues in the audio by sometimes hiding the tone description alone or together with the transcript. It also scores the start and end times of each utterance.

<details>
<summary>How M-TAG trains on a recording</summary>

The first pass trains the model to write the full answer. A second pass scores the emotion label and time boundaries with parts of the text hidden. The audio stays available throughout.

![M-TAG training objective showing full-sequence supervision and masked emotion and timestamp losses](docs/assets/mtag-objective.png)

[Figure 1 and the training schedule](https://abdohelmy.github.io/projects/emo-tag/method.html#method)

</details>

[Quick start](#quick-start) · [Training recipes](#training-recipes) · [Run a saved adapter](docs/evaluation.md#predict-on-one-recording) · [Troubleshooting](docs/training.md#troubleshooting)

## Checkpoints

Choose a backbone to open its final Emo-TAG checkpoint on Hugging Face.

- [Qwen2-Audio 7B](https://huggingface.co/abdohelmy/Emo-TAG-Qwen2-Audio-7B)
- [Qwen2.5-Omni 3B](https://huggingface.co/abdohelmy/Emo-TAG-Qwen2.5-Omni-3B)
- [Qwen2.5-Omni 7B](https://huggingface.co/abdohelmy/Emo-TAG-Qwen2.5-Omni-7B)

Each repository includes a LoRA adapter, its processor, and an example for running inference on a WAV file. Use the processor that comes with the adapter to preserve the timestamp tokens.

## Quick start

You’ll need your own recordings and annotations. If you’re starting with raw data from IEMOCAP, MELD, MAFW, DFEW, EmoV-DB or MER, follow the [data preparation guide](docs/data_preparation.md#corpus-scripts) first.

### 1. Install the training dependencies

Use a Python 3.10+ environment with CUDA-enabled PyTorch. After cloning the repository, run the examples from its root directory.

```bash
git clone https://github.com/abdohelmy/Emo-TAG.git
cd Emo-TAG
python -m pip install transformers==4.57.1 peft==0.18.0 accelerate librosa numpy soundfile
mkdir -p data/audio logs
```

### 2. Prepare a training example

Suppose you saved just the reply above as `data/audio/clip_001.wav`. Its timestamps now start at zero. Put one JSON object per recording in `data/train.jsonl`.

```json
{"id":"clip_001","audio_path":"clip_001.wav","target_text":"[speech] <speaker2>: \"I got the job!\" from <|0.00|>s to <|1.25|>s, [tone] bright, fast, laughing, [emotion] happiness."}
```

Save this list as `data/train.json`. It tells the trainer where to find the annotations and how to resolve `audio_path`.

```json
[
  {"name": "train", "jsonl_path": "data/train.jsonl", "audio_root": "data/audio"}
]
```

You can [check the files on CPU](docs/data_preparation.md#check-the-data-before-training) before requesting a GPU. If you only have transcripts and emotion labels, use the [recipe without timestamps](#training-recipes) for both the check and the job.

### 3. Try ten updates

The [NVIDIA launcher](scripts/run_mtag_nvidia.sh) requests one A40. Adjust the Slurm account, partition and GPU type for your cluster. If you already have a GPU, you can [run the launcher without Slurm](docs/training.md#launcher-defaults).

This short run skips validation and enables the emotion and timestamp losses immediately so you can check them in the logs.

```bash
export TRAIN_CONFIG="$PWD/data/train.json"
MAX_STEPS=10 LOGGING_STEPS=1 GRADIENT_ACCUMULATION_STEPS=1 \
  MULTI_SPAN_AUX_LOSS_DISABLED_EPOCHS=0 MULTI_SPAN_AUX_LOSS_RAMP_EPOCHS=0 \
  RUN_DEVSET_EVAL=false sbatch scripts/run_mtag_nvidia.sh
```

Check `logs/emote-mtag-<job-id>.out` for the number of clips loaded and the values of `train/emotion_ce`, `train/start_timestamp_ce` and `train/end_timestamp_ce`. This run checks the training setup. Use a larger dataset to judge accuracy.

### 4. Train and validate

Point `data/train.json` at your full training set. Create `data/dev.json` in the same format, using held-out recordings and a separate JSONL file.

```bash
export TRAIN_CONFIG="$PWD/data/train.json"
export EVAL_CONFIG="$PWD/data/dev.json"
sbatch scripts/run_mtag_nvidia.sh
```

The launcher trains for 40 epochs, starting with two epochs of supervised fine-tuning (SFT). On one GPU, the default batch is 8 clips per update and the peak learning rate is `1e-4`. Validation runs every 500 updates. If you don’t have a validation set yet, use `RUN_DEVSET_EVAL=false sbatch scripts/run_mtag_nvidia.sh`.

The final LoRA adapter and processor go in `$WORK/checkpoints/<backbone>-<job-id>/`, where `WORK` defaults to the repository root. See [evaluation](docs/evaluation.md) for predictions, scores and checkpoint selection.

## Training recipes

Both M-TAG and the SFT baseline use [train_mtag.py](train_mtag.py). `TARGET_MODE` controls what the model writes. `LOSS_MODE` controls which predictions contribute to training. To compare M-TAG with SFT on the same task, change only `LOSS_MODE`.

| Experiment | `TARGET_MODE` | `LOSS_MODE` |
| --- | --- | --- |
| M-TAG with transcript, times, tone and emotion (launcher default) | `speech_timestamp_tone_emotion` | `sft_emotion_timestamp` |
| SFT baseline with the same output | `speech_timestamp_tone_emotion` | `sft` |
| Omit tone descriptions | `speech_timestamp_emotion` | `sft_emotion_timestamp` |
| Transcript and emotion only | `speech_emotion` | `sft_emotion` |
| Predict only when each emotion occurs | `timestamp_emotion` | `sft_emotion_timestamp` |

The default backbone is `qwen2-audio` (Qwen2-Audio-7B-Instruct). You can also use `qwen2.5-omni-3b` or `qwen2.5-omni-7b`. This example trains Omni 3B on transcripts and emotion labels alone.

```bash
BACKBONE=qwen2.5-omni-3b TARGET_MODE=speech_emotion LOSS_MODE=sft_emotion \
  sbatch scripts/run_mtag_nvidia.sh
```

## Guides

The examples above use the launcher defaults. If you run `python train_mtag.py` directly, [the defaults differ](docs/training.md#launcher-defaults), including the target format and loss.

| Guide | What it covers |
| --- | --- |
| [Data preparation](docs/data_preparation.md) | Clean recordings, annotate tone, and combine utterances with pauses or overlaps. |
| [Training](docs/training.md) | Choose a [target format](docs/training.md#target-formats) and [loss mode](docs/training.md#loss-modes), adjust masking and batch size, or enable Weights & Biases. |
| [Evaluation](docs/evaluation.md) | Run a Qwen2-Audio adapter on a WAV file, compare checkpoints, or inspect validation scores for either backbone family. |
| [GRPO](docs/grpo.md) | Continue training a Qwen2-Audio adapter with rewards for emotion, timing and answer quality. |

## Results

The [project results](https://abdohelmy.github.io/projects/emo-tag/results.html#results) report the following averages over three runs. The [paper settings](docs/training.md#paper-settings) differ from the launcher defaults.

| Benchmark | Metric | Emo-TAG | Best baseline in Table 2 |
| --- | --- | ---: | ---: |
| MELD Multi-Span | Emotion-Duration F1 | **54.55%** | 31.43% (Audio-Reasoner) |
| IEMOCAP Multi-Span | Emotion-Duration F1 | **63.72%** | 28.55% (Audio-Reasoner) |
| MME-Emotion | Mean emotion segment accuracy across Noise, Wild and Lab | **45.68%** | 40.30% (FlamingoNext) |

## Citation

```bibtex
@misc{mohamed2026finding,
  title         = {Finding Emotions Where They Belong: Rethinking Audio Emotion Recognition through Masked Temporal Affective Grounding},
  author        = {Mohamed, Abdelrahman and Hansen, Lars Kai and Tan, Zheng-Hua},
  year          = {2026},
  eprint        = {2609.32804},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/abs/2609.32804}
}
```
