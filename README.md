# Emote LUMI

Train audio emotion recognition models on LUMI or an NVIDIA Slurm cluster. The dataset scripts turn source recordings and annotations into audio clips and JSONL records. The supervised trainer learns to generate structured text from audio, including emotion labels and, depending on the target format, speech, tone, and timestamps.

Start with the dataset pipeline for your corpus, then run [M-TAG training](#m-tag-training). For Qwen2-Audio, the resulting adapter can also initialize [GRPO training](#grpo-training).

## Data creation and preprocessing

The dataset pipelines extract or clean audio, check speech against reference transcripts, and produce annotations for training. Some datasets separate audio preparation from tone annotation.

| Dataset | Scripts | Role |
| --- | --- | --- |
| IEMOCAP | `prepare_iemocap_audio.py`, `annotate_iemocap_tone.py` | Prepare utterance audio, check speaker boundaries and transcript agreement, then add speech/tone targets |
| MELD | `prepare_meld_audio.py`, `annotate_meld_tone.py` | Clean utterance audio with VAD, ASR checks, and alignment, then annotate tone and structured targets |
| MAFW / DFEW | `prepare_mafw_dfew_audio.py`, `annotate_mafw_dfew_tone.py` | Extract and select audio from video, transcribe speech, then generate and validate speech/tone annotations |
| EmoV-DB | `prepare_emovdb.py` | Prepare audio and generate speech, tone, emotion, and timeline annotations |
| MER | `prepare_mer.py` | Prepare audio and structured annotations; `mer_dataset.py` contains dataset loaders |
| RAVDESS | `ravdess_dataset.py` | Load speech samples and map filename emotion labels |

For MELD and IEMOCAP, run the audio stage first and point the tone stage at the resulting records. Set the corpus, model, and output paths in each script before running it. The audio and annotation dependencies vary by corpus and can include FFmpeg, Whisper, WhisperX, Audio Flamingo, and Qwen.

Use `split_iemocap.py` to hold out Session 05 and `normalize_emotion_labels.py` to normalize labels. Separate test-audio cleaning scripts are available for [IEMOCAP](clean_iemocap_test_audio.py) and [MELD](clean_meld_test_audio.py).

To hold out Session 05 or merge several datasets under one audio root, run from the project directory.

```bash
python split_iemocap.py data/iemocap.jsonl data/train.jsonl data/test.jsonl
python join_datasets.py --manifest train_datasets.json --audio-root data --output data/combined.jsonl --output-config data/combined.json
```

### Dataset configuration

Training and evaluation use JSON configs that list JSONL annotations and media roots. Each entry identifies one dataset and the location of its audio.

```json
[
  {
    "name": "my-dataset",
    "jsonl_path": "/path/to/annotations.jsonl",
    "audio_root": "/path/to/audio"
  }
]
```

JSONL records contain media paths and annotations such as emotion labels, speech, timestamps, and `target_text`. The exact fields depend on the pipeline and training target mode. For example, one timestamped target can describe both delivery and emotion.

```text
[speech] <speaker1>: "example transcript" from <|0.00|>s to <|1.25|>s,
[tone] quiet, steady delivery, [emotion] neutral.
```

`train_datasets.json` lists the training mixture, including single, multiple, and overlapping utterance datasets. `eval_datasets.json` lists evaluation datasets, including raw, cleaned, multiple-utterance, overlapping, and noisy variants.

## M-TAG training

The training entry point is [train_mtag.py](train_mtag.py). It runs M-TAG and the supervised fine-tuning (SFT) baseline with LoRA. Both launchers select `LOSS_MODE=sft_emotion_timestamp` to combine next-token, emotion, and timestamp losses. For the SFT baseline, use `LOSS_MODE=sft`. `TARGET_MODE` sets the annotation format. `LOSS_MODE` selects token prediction, emotion classification, timestamp prediction, or a combination. The launcher also controls dataset warmup, modality masking, evaluation frequency, and checkpoint saving.

### NVIDIA Slurm cluster

[run_mtag_nvidia.sh](run_mtag_nvidia.sh) requests one A40, 12 CPUs, 64 GB of host memory and 72 hours on the `aicentre` partition and account. Activate your CUDA-enabled training environment and submit from the repository root. Update the JSONL and audio paths in your dataset manifests to point to storage visible on the compute node.

```bash
mkdir -p logs
sbatch run_mtag_nvidia.sh
```

The job uses `train_datasets.json` and `eval_datasets.json` by default. To use different manifests and the Omni 3B backbone, submit with your cluster paths.

```bash
BACKBONE=qwen2.5-omni-3b TRAIN_CONFIG=/path/to/train.json EVAL_CONFIG=/path/to/eval.json sbatch run_mtag_nvidia.sh
```

The launcher starts one Python process with a training batch size of one and eight gradient accumulation steps. It uses the trainer defaults for loss weights and warmup schedules. Checkpoints go to `$WORK/checkpoints/<backbone>-<job-id>`, with `WORK` defaulting to the repository root. Slurm writes stdout and stderr separately under `logs/`.

### LUMI Slurm cluster

Run the launcher from the repository root on LUMI. It requests eight GPUs. Before submitting, edit these settings in [run_mtag_lumi.sh](run_mtag_lumi.sh).

1. Set the Slurm account, container and environment paths for your installation.
2. The launcher defaults to `train_datasets.json` and `eval_datasets.json`. Set `TRAIN_CONFIG` and `EVAL_CONFIG` to select other manifests. Paths in the supplied lists are relative to the repository root.
3. Set `OUTPUT_DIR` to a separate checkpoint directory for each experiment. Resume from a checkpoint trained with the same backbone.

Choose one command per run.

| Backbone | Slurm command |
| --- | --- |
| Qwen2-Audio-7B-Instruct (default) | `sbatch run_mtag_lumi.sh` |
| Qwen2.5-Omni-3B | `BACKBONE=qwen2.5-omni-3b sbatch run_mtag_lumi.sh` |
| Qwen2.5-Omni-7B | `BACKBONE=qwen2.5-omni-7b sbatch run_mtag_lumi.sh` |

The launcher selects the `speech_timestamp_tone_emotion` target format and the `sft_emotion_timestamp` loss. It applies LoRA to the text decoder and audio encoder. For a local copy of a model, set `MODEL_ID` to its checkpoint path and select the matching `BACKBONE`.

Omni uses the Thinker to generate text from audio. Enabling projector training also trains `audio_tower.proj`. Use Python 3.10 or newer with PyTorch, Transformers, PEFT, Accelerate, librosa and NumPy. The CPU checks used Transformers 4.57.1 and PEFT 0.18.0. Training timestamp-token rows in an untied output head requires PEFT 0.18.0 or newer.

### Training code layout

`train_mtag.py` is the launch entry point. Its implementation is split
into the `emote/` package:

| Module | Responsibility |
| --- | --- |
| `config.py` | Environment settings, prompts, and label mappings |
| `backbones.py`, `models.py` | Backbone selection, model loading, LoRA, and projectors |
| `annotations.py` | Target parsing, timestamps, and emotion/span metrics |
| `audio.py`, `datasets.py` | Audio processing, datasets, and sampling |
| `collator.py` | Processor batching and loss/source masks |
| `distributed.py` | Rank, device, and synchronization helpers |
| `evaluation.py` | Generation, evaluation callbacks, and best checkpoints |
| `trainer.py` | Weighted losses, masking, diagnostics, and warmup callbacks |
| `training.py` | Assemble the model, datasets, callbacks, and training run |

The standalone GRPO trainer uses `grpo_objective.py` for reward normalization and the clipped token loss. The M-TAG trainer and checkpoint evaluator share span and classification helpers in `metrics.py`.

## Experiment tracking

W&B logging requires a nonempty `WANDB_API_KEY` in the job environment. An unset, empty, or whitespace-only key skips tracking during training and evaluation. The NVIDIA launcher defaults to `REPORT_TO=none`; set `REPORT_TO=wandb` to enable it with a key.

## GRPO training

`train_grpo.py` continues training from a Qwen2-Audio SFT LoRA checkpoint using group-relative rewards. Its reward components cover output format, timestamps, emotion, speech, and tone. It also supports a reference-model KL penalty, distributed generation, periodic evaluation, and W&B logging.

Edit [grpo_lumi.yaml](grpo_lumi.yaml) before submitting the job.

- `model.sft_checkpoint_dir` and `model.processor_dir` for the SFT adapter and saved processor/tokenizer.
- `model.output_dir`, `data.train_config`, and `eval.config_path` for checkpoints and datasets.
- Generation settings, reward weights, KL settings, and evaluation frequency.

Submit from the repository root.

```bash
sbatch run_grpo_lumi.sh
```

The launcher runs `train_grpo.py --config grpo_lumi.yaml` on eight GPUs. The Python entry point also accepts `--config` for other YAML configurations.

## Evaluation

To score a Qwen2-Audio adapter, pass its directory and the evaluation dataset manifest to the checkpoint evaluator. Replace the example path with your saved checkpoint.

```bash
python evaluate_checkpoints.py --checkpoints /path/to/checkpoint --eval_config eval_datasets.json
```

For baseline emotion predictions, use [evaluate_baselines.py](evaluate_baselines.py). For structured emotion and timestamp scoring across audio models, edit the model list and paths in [eval_audio_models_config.json](eval_audio_models_config.json), then run the evaluator.

```bash
python evaluate_audio_models.py --config eval_audio_models_config.json
```

## Tests

Run the CPU suite from the repository root with the training dependencies and pytest installed.

```bash
python -m pytest -q tests/
```

The tests use small Qwen2-Audio and Omni models to exercise audio training, masking, generation, timestamp-token gradients, and adapter reloads. Full pretrained, 4-bit GPU, and distributed LUMI runs require separate validation.
