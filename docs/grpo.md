# Continuing training with GRPO

[Quick start](../README.md#quick-start) · [Data preparation](data_preparation.md) · [Training](training.md) · [Evaluation](evaluation.md)

You can continue training a Qwen2-Audio adapter with [Group Relative Policy Optimization](../training/grpo/train.py). GRPO samples several answers for each recording, scores them, and learns from the differences within the group. Depending on the target, the scores cover format, timing, emotion, transcript accuracy, tone, and sentiment.

## Prepare the configuration

Start with a completed **Qwen2-Audio** run and the [training environment](../README.md#quick-start). Run these commands from the repository root. The [example configuration](../configs/grpo_lumi.yaml) uses `$WORK` in its paths. Set it to the directory that holds your checkpoints.

```bash
python -m pip install PyYAML sentence-transformers
export WORK="$PWD"
cp configs/grpo_lumi.yaml configs/grpo.yaml
```

Edit `configs/grpo.yaml` before starting the job.

| Setting | What to use |
| --- | --- |
| `model.sft_checkpoint_dir` | The adapter directory containing `adapter_config.json`, for example `$WORK/checkpoints/qwen2-audio-12345`. |
| `model.processor_dir` | The saved processor. Use the same directory if you chose the final adapter. |
| `model.output_dir` | A new directory for the GRPO run. |
| `data.train_config` | A [manifest](data_preparation.md#annotations-and-manifests) such as `data/train.json`. |
| `eval.config_path` and `eval.output_dir` | The validation manifest and where to save predictions. To skip validation, set `enabled: false` under `eval`. |
| `sft.target_mode` | The target format used to train the adapter. The default is `speech_emotion`. |

For a run trained with the default NVIDIA launcher, add this top-level section to your copy.

```yaml
sft:
  target_mode: speech_timestamp_tone_emotion
```

If you used custom prompts, copy them into `sft.system_prompt` and `sft.user_prompt`. These take precedence over the prompt environment variables.

## Run on a GPU

```bash
python train_grpo.py --config configs/grpo.yaml
```

The trainer writes numbered checkpoints and the final adapter to `model.output_dir`. Keep `data.max_seconds` and `data.timestamp_step` consistent with the earlier training run.

## Adjust the rewards and memory use

- `training.num_generations_per_gpu` sets how many answers each GPU generates for one clip. Use at least two answers across all GPUs so the trainer can compare them.
- The weights under `rewards` determine how much each score contributes. For example, `timestamp_weight` controls the importance of getting the boundaries right. Tone scoring uses `sentence-transformers`.
- With `kl.use_kl_penalty` enabled, GRPO loads a frozen reference model alongside the trainable model. `kl.beta` controls the penalty for departing from that reference. If memory is tight, disabling the penalty frees the reference model’s memory and changes the training objective.

On LUMI, update the account, container and environment paths in [run_grpo_lumi.sh](../scripts/run_grpo_lumi.sh), then submit with `GRPO_CONFIG=configs/grpo.yaml sbatch scripts/run_grpo_lumi.sh`.
