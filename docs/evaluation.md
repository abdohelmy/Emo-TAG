# Evaluation and inference

[Quick start](../README.md#quick-start) · [Data preparation](data_preparation.md) · [Training](training.md) · [GRPO](grpo.md)

Use [validation during training](#validation-during-training) for Qwen2-Audio and both Qwen2.5-Omni sizes. For a saved **Qwen2-Audio** adapter, you can [predict on one recording](#predict-on-one-recording) without labels or [compare checkpoints](#compare-checkpoints) on a labeled dataset.

Run the examples from the repository root. Replace `checkpoints/qwen2-audio-12345` with your run directory.

## Validation during training

The trainer generates answers on the validation set every 500 updates (`EVAL_EVERY_N_STEPS`). To get a score before training starts, set `RUN_INITIAL_EVAL=true`. For a quick check, limit each dataset with `EVAL_MAX_SAMPLES_PER_DATASET=20`. The default is all clips, one at a time per GPU (`PER_DEVICE_EVAL_BATCH_SIZE=1`).

If answers stop mid-sentence, check `EVAL_MAX_NEW_TOKENS` (120). For longer clips, the trainer increases the limit based on the reference length and `GEN_TOKENS_PER_TARGET_SEGMENT` (90), up to `EVAL_MAX_NEW_TOKENS_CAP` (512).

For example, this job scores up to 20 clips per dataset before the first update and then every 100 updates.

```bash
TRAIN_CONFIG=data/train.json EVAL_CONFIG=data/dev.json RUN_INITIAL_EVAL=true \
  EVAL_EVERY_N_STEPS=100 EVAL_MAX_SAMPLES_PER_DATASET=20 \
  sbatch scripts/run_mtag_nvidia.sh
```

## Where to find your results

The default `OUTPUT_DIR` is `$WORK/checkpoints/<backbone>-<job-id>`. `WORK` defaults to the repository root.

| Inside `OUTPUT_DIR` | What you’ll find |
| --- | --- |
| `devset_eval/predictions/` | Individual predictions and reference answers |
| `devset_eval/summaries/` | Scores by dataset and per-emotion results |
| `checkpoint-<step>/` | Trainer state for resuming a run. `SAVE_STEPS=1000` saves every 1,000 updates and the trainer keeps up to six regular checkpoints. |
| `best_checkpoint/` | The best adapter and processor if `SAVE_BEST_CHECKPOINT=true` |
| Top level | Final adapter and processor after training finishes |

`BEST_CHECKPOINT_METRIC` defaults to `single_span_emotion_accuracy`. For recordings with several utterances, try `multi_span_emotion_segment_f1`. For timing, use `timestamp_mean_iou`, which measures how closely predicted spans overlap the reference spans. Pick a metric that appears in your validation summary.

### Resume training

To keep the optimizer and scheduler state, set `CHECKPOINT` to a numbered checkpoint. Use the same model, target, manifests and training settings as the original run.

```bash
CHECKPOINT=checkpoints/qwen2-audio-12345/checkpoint-1000 sbatch scripts/run_mtag_nvidia.sh
```

## Predict on one recording

The [checkpoint evaluator](../evaluation/checkpoints.py) includes helpers you can use directly in Python. This example loads the final Qwen2-Audio adapter and processor on GPU 0 and prints a prediction for a WAV file. It uses the default launcher’s prompts, clip length and timestamp spacing. Match these to your run if you changed them.

```python
from pathlib import Path

from evaluation.checkpoints import (
    QwenAudioPromptBuilder,
    generate_prediction,
    load_audio,
    load_model_for_checkpoint,
    prepare_processor,
)
from shared.prompts import prompts_for_mode

checkpoint = "checkpoints/qwen2-audio-12345"
model_id = "Qwen/Qwen2-Audio-7B-Instruct"
processor = prepare_processor(checkpoint, model_id, max_seconds=30, timestamp_step=0.25)
model = load_model_for_checkpoint(checkpoint, model_id, processor, bf16=True, gpu_id=0)
system, user = prompts_for_mode("speech_timestamp_tone_emotion")
prompt = QwenAudioPromptBuilder(processor, system, user)
audio = load_audio(Path("data/audio/clip_001.wav"), sr=16000, max_seconds=30)
print(generate_prediction(model, processor, prompt, audio, sr=16000, max_new_tokens=256))
```

## Compare checkpoints

For a quick check on one GPU, score the first eligible clip from each dataset in [your validation manifest](data_preparation.md#annotations-and-manifests). Each clip needs a reference emotion. Include start and end times for timing scores.

```bash
python -m evaluation.checkpoints \
  --checkpoints base checkpoints/qwen2-audio-12345 \
  --eval_config data/dev.json --batch_size 1 --max_samples_per_dataset 1 \
  --output_dir checkpoint_eval_outputs --no-wandb
```

`base` runs the original Qwen2-Audio model alongside your adapter. Remove `--max_samples_per_dataset 1` to score all clips. Open `checkpoint_eval_outputs/all_checkpoint_summaries.json` for the combined scores. Each model also gets a directory with `predictions/` and `summaries/`.

The evaluator has its own default prompt. To match training, set `SYSTEM_PROMPT` and `USER_PROMPT` before running the command, or pass `--system_prompt` and `--user_prompt` directly. For the default launcher format, these commands read the prompts from [shared/prompts.py](../shared/prompts.py).

```bash
export SYSTEM_PROMPT="$(python -c 'from shared.prompts import prompts_for_mode; print(prompts_for_mode("speech_timestamp_tone_emotion")[0])')"
export USER_PROMPT="$(python -c 'from shared.prompts import prompts_for_mode; print(prompts_for_mode("speech_timestamp_tone_emotion")[1])')"
```

## Other baselines

[baselines.py](../evaluation/baselines.py) compares emotion predictions across models. For structured answers and timing scores, edit [eval_audio_models_config.json](../configs/eval_audio_models_config.json) and run `python -m evaluation.audio_models --config configs/eval_audio_models_config.json`.
