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
| MER | `prepare_mer.py`, `mer_dataset.py` | Prepare structured annotations or load Track 1 audio and video batches |
| RAVDESS | `ravdess_dataset.py` | Load speech samples and map filename emotion labels |

Run the preparation scripts from the directory containing your corpus folders. Relative paths resolve from the working directory. Check the settings at the end of each script for the corpus, model, split, and output directory. Depending on the pipeline, you may need FFmpeg, Silero VAD, Whisper, WhisperX, Praat-Parselmouth, Audio Flamingo, and Qwen.

For MELD and IEMOCAP, run the audio stage first. The tone scripts read from `meld_train_final_GOLD/` and `iemocap_final_Gold/` by default. For MAFW or DFEW, set the same dataset, split, and output directory in both scripts. The audio example processes 15 DFEW clips and the tone example selects MAFW. Set `max_samples=None` to process the full split.

The scripts share WAV and interval utilities in [preprocessing.py](emote/preprocessing.py), transcript and acoustic checks in [alignment.py](emote/alignment.py), and annotation helpers in [tone.py](emote/tone.py). Corpus-specific label mappings, prompts, and output formats stay with the corresponding pipeline.

The standalone MER loaders use pandas to read Track 1 CSVs. `MERDataset` reads WAV files under `audio/` for HuBERT. `MERDataset_Video` reads MP4 files alongside the CSVs and uses Decord and torchvision to prepare clips for CLIP.

To clean test audio and normalize labels, supply the paths for your corpus. The cleaners write JSONL records under `--output_root`. Normalization writes a separate file.

```bash
python clean_iemocap_test_audio.py --iemocap_root data/IEMOCAP/IEMOCAP_full_release --output_root data/iemocap_test
python normalize_emotion_labels.py data/iemocap_test/iemocap_test.jsonl data/iemocap_test/normalized.jsonl
python clean_meld_test_audio.py --test_csv_path data/MELD/MELD.Raw/test_sent_emo.csv --test_media_root data/MELD/MELD.Raw/output_repeated_splits_test --output_root data/meld_test
```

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

The training entry point is [train_mtag.py](train_mtag.py). It runs M-TAG and the supervised fine-tuning (SFT) baseline with LoRA. `TARGET_MODE` sets the annotation format. `LOSS_MODE` selects the training objectives.

| How you start training | Default target format | Default losses |
| --- | --- | --- |
| `python train_mtag.py` | `speech_emotion` | `sft_emotion` |
| NVIDIA or LUMI Slurm launcher | `speech_timestamp_tone_emotion` | `sft_emotion_timestamp` |

Both launchers combine next-token, emotion, and timestamp losses. Set `LOSS_MODE=sft` for the SFT baseline. To evaluate the dev set before the first training step, set `RUN_INITIAL_EVAL=true`. This is off by default and requires dev evaluation to be enabled.

The Python prompt defaults for all six target formats live in [prompts.py](emote/prompts.py). The NVIDIA launcher uses these defaults unless you set prompt environment variables. The LUMI launcher defines its own prompt text in [run_mtag_lumi.sh](run_mtag_lumi.sh).

Both batch files accept overrides at submission time. For example, this runs five epochs and saves every 250 steps. A positive `MAX_STEPS` overrides the epoch count. Set `CHECKPOINT` to a saved trainer checkpoint to resume.

```bash
LEARNING_RATE=5e-5 NUM_TRAIN_EPOCHS=5 SAVE_STEPS=250 sbatch run_mtag_nvidia.sh
```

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

The launcher uses `python -m torch.distributed.run` to start one training process per visible GPU. To request multiple GPUs on one node, override the Slurm GPU count.

```bash
sbatch --gres=gpu:a40:2 run_mtag_nvidia.sh
```

The default training batch size is one per GPU, with eight gradient accumulation steps. The batch file lists the loss weights and warmup schedules. Checkpoints go to `$WORK/checkpoints/<backbone>-<job-id>`, with `WORK` defaulting to the repository root. Slurm writes stdout and stderr separately under `logs/`.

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

The launcher applies LoRA to the text decoder and audio encoder. For a local copy of a model, set `MODEL_ID` to its checkpoint path and select the matching `BACKBONE`.

Omni uses the Thinker to generate text from audio. Enabling projector training also trains `audio_tower.proj`. Use Python 3.10 or newer with PyTorch, Transformers, PEFT, Accelerate, librosa and NumPy. The CPU checks used Transformers 4.57.1 and PEFT 0.18.0. Training timestamp-token rows in an untied output head requires PEFT 0.18.0 or newer.

### Training code layout

The training scripts use the following modules in [emote/](emote/).

| Module | Responsibility |
| --- | --- |
| `config.py`, `environment.py` | M-TAG settings, label mappings, and environment variable parsing |
| `prompts.py`, `timestamps.py` | Shared prompts, timestamp vocabulary, rounding, and time shifts |
| `backbones.py`, `models.py` | Backbone selection, model loading, LoRA, and projectors |
| `annotations.py`, `metrics.py` | Target parsing, span matching, and emotion and timestamp scores |
| `audio.py`, `datasets.py` | Audio processing, datasets, and sampling |
| `collator.py` | Processor batching and loss/source masks |
| `distributed.py` | Rank, device, and synchronization helpers |
| `evaluation.py` | Generation, evaluation callbacks, and best checkpoints |
| `trainer.py` | Weighted losses, masking, diagnostics, and warmup callbacks |
| `training.py` | Assemble the model, datasets, callbacks, and training run |
| `grpo_runtime.py`, `grpo_checkpoint.py` | GRPO job settings, device selection, checkpoint saving and recovery |
| `grpo_objective.py` | Group reward normalization and clipped token loss |
| `tracking.py` | Check whether W&B logging is enabled |

## Experiment tracking

W&B logging requires a nonempty `WANDB_API_KEY` in the job environment. An unset, empty, or whitespace-only key skips tracking during training and evaluation. The NVIDIA launcher defaults to `REPORT_TO=none` and LUMI M-TAG defaults to `REPORT_TO=wandb`. GRPO uses `wandb.enabled` in the YAML file. Set `WANDB_MODE=disabled` to skip tracking on any launcher.

With the key already in your environment, you can set the project and run name for a single job. Set `WANDB_ENTITY` for a team account and `WANDB_DIR` for a custom logging directory.

```bash
REPORT_TO=wandb WANDB_PROJECT=emote WANDB_RUN_NAME=omni-3b BACKBONE=qwen2.5-omni-3b sbatch run_mtag_nvidia.sh
```

## GRPO training

`train_grpo.py` continues training from a Qwen2-Audio SFT LoRA checkpoint using group-relative rewards. Its reward components cover output format, timestamps, emotion, speech, and tone. It also supports a reference-model KL penalty, distributed generation, periodic evaluation, and W&B logging.

Edit [grpo_lumi.yaml](grpo_lumi.yaml) before submitting the job.

- `model.sft_checkpoint_dir` and `model.processor_dir` for the SFT adapter and saved processor/tokenizer.
- `model.output_dir`, `data.train_config`, and `eval.config_path` for checkpoints and datasets.
- Generation settings, reward weights, KL settings, and evaluation frequency.

Match the target format and prompts to the adapter you are loading. GRPO defaults to `speech_emotion`. For an adapter trained with the default Slurm target format, add this section to the YAML file.

```yaml
sft:
  target_mode: speech_timestamp_tone_emotion
```

GRPO reads the same Python prompt defaults and environment overrides as M-TAG. YAML values for `sft.system_prompt` and `sft.user_prompt` take precedence. If the adapter used LUMI's custom prompts, copy the matching text into those fields or export the same prompt variables before submitting.

Submit from the repository root after setting the account, container and environment paths in [run_grpo_lumi.sh](run_grpo_lumi.sh).

```bash
mkdir -p logs
sbatch run_grpo_lumi.sh
```

The launcher runs `train_grpo.py --config grpo_lumi.yaml` on eight GPUs. Set `GRPO_CONFIG` to choose another YAML file. The commented exports in the batch script show optional overrides. For example, `GRPO_LEARNING_RATE=5e-7 GRPO_NUM_EPOCHS=2 sbatch run_grpo_lumi.sh` changes only those two training settings. If you change the adapter, set both `GRPO_SFT_CHECKPOINT_DIR` and `GRPO_PROCESSOR_DIR` to the corresponding paths. The Python entry point also accepts `--config` for other YAML configurations.

## Evaluation

To score a Qwen2-Audio adapter, pass its directory with `--checkpoints` or set `CHECKPOINTS` to a comma-separated list. Use `--checkpoints base` for the base model. The evaluator reads the repository's `eval_datasets.json` unless you specify another manifest.

```bash
python evaluate_checkpoints.py --checkpoints /path/to/checkpoint --eval_config eval_datasets.json
```

For baseline emotion predictions, use [evaluate_baselines.py](evaluate_baselines.py). For structured emotion and timestamp scoring across audio models, edit the model list and paths in [eval_audio_models_config.json](eval_audio_models_config.json), then run the evaluator.

```bash
python evaluate_audio_models.py --config eval_audio_models_config.json
```

## Tests

Run the CPU suite from the repository root with the training dependencies, PyYAML, SoundFile, and pytest installed. Install pandas and Pillow to include the MER audio and video batching tests.

```bash
python -m pytest -q tests/
```

The tests use small Qwen2-Audio and Omni models to exercise audio training, masking, generation, timestamp-token gradients, and adapter reloads. They also cover prompt overrides, evaluation scheduling, GRPO checkpoint recovery, and MER batching. Full pretrained, 4-bit GPU, and distributed LUMI runs require separate validation.
