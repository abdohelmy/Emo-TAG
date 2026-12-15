# Preparing audio and annotations

[Quick start](../README.md#quick-start) · [Training](training.md) · [Evaluation](evaluation.md)

If your clips already have transcripts, timestamps and emotion labels, start with [annotations and manifests](#annotations-and-manifests). For raw recordings, start with the [corpus scripts](#corpus-scripts). You can also [combine annotated clips](#combine-several-utterances-in-one-recording) to create conversations with pauses or overlapping speech.

Run all commands from the repository root. You’ll need your own copy of each dataset.

## Annotations and manifests

Use one **JSONL** file per set of recordings. Each line is a separate JSON object, even when several people speak in one recording. The **JSON** manifest lists the files to load for a training or validation run.

```text
data/
├── audio/
│   └── clip_001.wav
├── train.jsonl
└── train.json
```

Here’s one line in `data/train.jsonl` for a 1.25-second recording.

```json
{"id":"clip_001","audio_path":"clip_001.wav","target_text":"[speech] <speaker2>: \"I got the job!\" from <|0.00|>s to <|1.25|>s, [tone] bright, fast, laughing, [emotion] happiness."}
```

If you also have the full conversation as `data/audio/clip_002.wav`, add a second line. Use `\n` inside the string to separate the two utterances.

```json
{"id":"clip_002","audio_path":"clip_002.wav","target_text":"[speech] <speaker1>: \"Did you hear back?\" from <|0.00|>s to <|1.50|>s, [tone] quiet, rising pitch, [emotion] neutral.\n[speech] <speaker2>: \"I got the job!\" from <|1.75|>s to <|3.00|>s, [tone] bright, fast, laughing, [emotion] happiness."}
```

Save the following manifest as `data/train.json`.

```json
[
  {
    "name": "train",
    "jsonl_path": "data/train.jsonl",
    "audio_root": "data/audio"
  }
]
```

The trainer reads `jsonl_path` and `audio_root` relative to the working directory. It looks for `clip_001.wav` under `audio_root`, or beside the JSONL file if you omit `audio_root`.

Create `data/dev.json` the same way, using a different name and JSONL file for your validation clips. Keep the test set separate if you’ll use validation scores to pick a checkpoint.

The example manifests [train_datasets.json](../configs/train_datasets.json) and [eval_datasets.json](../configs/eval_datasets.json) refer to the original experiment directories. Keep only the entries you need and update their paths. The loader reads every entry, so the two `MELD_multiple` entries in the training manifest count the same clips twice.

The default launcher expects a transcript, timestamps, tone and emotion for each utterance. If your labels cover fewer fields, choose a [target format and matching loss](../README.md#training-recipes). For example, with `TARGET_MODE=speech_emotion` and `LOSS_MODE=sft_emotion`, the target can be as short as `[speech] <speaker2>: "I got the job!", [emotion] happiness.`

The loader converts audio to 16 kHz mono and keeps the first 30 seconds by default. Check that the timestamps refer to the exact recording you supply, especially after trimming.

## Check the data before training

This command uses the training loader to check the manifest, count usable records and decode the first clip. It runs on CPU without loading a model. Change `TARGET_MODE` and `LOSS_MODE` to match your run.

```bash
TARGET_MODE=speech_timestamp_tone_emotion LOSS_MODE=sft_emotion_timestamp python - <<'PY'
from training.mtag.datasets import AudioJsonlDataset

dataset = AudioJsonlDataset("data/train.json")
print(f"{len(dataset)} usable recordings")
sample = dataset[0]
print(f"{len(sample['audio']) / dataset.sr:.2f} seconds")
print(sample["final_target_text"])
PY
```

If the loader skips examples, check the [skip reasons](training.md#troubleshooting) before launching a job.

## Corpus scripts

Start with the recordings and transcripts for your corpus. The first step locates the speech and writes cleaned audio clips. The second adds a description of how each line sounds. For IEMOCAP and MELD, the training target keeps the original transcript and emotion label. Qwen uses that label when checking the tone description.

| Corpus | Prepare the recordings | Add tone and emotion annotations |
| --- | --- | --- |
| IEMOCAP | [Check speaker boundaries and transcripts](../preprocessing/iemocap/prepare_audio.py) | [Annotate the cleaned utterances](../preprocessing/iemocap/annotate_tone.py) |
| MELD | [Locate speech and align it with dialogue text](../preprocessing/meld/prepare_audio.py) | [Annotate the selected clips](../preprocessing/meld/annotate_tone.py) |
| MAFW / DFEW | [Extract speech from video](../preprocessing/mafw_dfew/prepare_audio.py) | [Check transcripts and annotate delivery](../preprocessing/mafw_dfew/annotate_tone.py) |
| EmoV-DB | [prepare_emovdb.py](../preprocessing/prepare_emovdb.py) | Same script |
| MER | [prepare_mer.py](../preprocessing/prepare_mer.py) | Same script |

Depending on the corpus, the scripts use FFmpeg for media conversion, Silero VAD for speech detection, Whisper or WhisperX for transcription and alignment, Praat-Parselmouth for acoustic features, and Audio Flamingo and Qwen for annotation. The [preprocessing diagram](https://abdohelmy.github.io/Emo-TAG-Website/method.html#data) shows how the steps fit together.

### IEMOCAP

For IEMOCAP, place `IEMOCAP/IEMOCAP_full_release` under the repository root or pass its location to `--iemocap-root` in the first command.

```bash
python -m preprocessing.iemocap.prepare_audio --split train
python -m preprocessing.iemocap.annotate_tone --split train
```

Training uses Sessions 1–4. To prepare Session 5, use `--split test` in both commands. Use `--split all` for a combined file. Older files named `train` may include Session 5, so check the IDs before using them for training.

The second command writes `iemocap_final_Gold/iemocap_train_GOLD_tone.jsonl`. Use that file as `jsonl_path` in your training manifest. If the stored audio paths already start with `iemocap_final_Gold/`, set `audio_root` to `"."`.

### MELD

The default training paths are `MELD/MELD.Raw/train_sent_emo.csv` and `MELD/MELD.Raw/train_splits/`. If you change `--media-root`, point it at just one split. MELD reuses clip names across splits.

```bash
python -m preprocessing.meld.prepare_audio --split train
python -m preprocessing.meld.annotate_tone --split train --qwen-batch-size 14 --skip-original-audio --timing
```

By default, Qwen processes one clip at a time. Increase `--qwen-batch-size` if you have GPU memory to spare. Failed batches retry one clip at a time. `--skip-original-audio` saves a second Flamingo pass that only adds debugging information. `--timing` prints elapsed time for each stage.

### MAFW and DFEW

The audio example currently selects 15 DFEW clips and the tone example expects MAFW. Set the same corpus, split, and output directory in both scripts. Use `max_samples=None` for the full split.

## Combine several utterances in one recording

The [multi-utterance builder](../preprocessing/multispan/build.py) combines annotated clips, shifts their timestamps and assigns speaker numbers within each new recording. For MELD, pass the annotation debug file so two lines spoken by the same character get the same tag.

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

## Inspect the acoustics of a single utterance

To compare a tone description with the recording, run [extract_acoustic_features.py](../preprocessing/extract_acoustic_features.py) on the single-utterance annotations. It measures pitch, loudness, rhythm, voice quality and spectral shape over the whole clip. The output is a separate analysis file. Training still uses the annotated JSONL.

```bash
python -m pip install praat-parselmouth scipy tqdm
python -m preprocessing.extract_acoustic_features \
  --input iemocap_final_Gold/iemocap_train_GOLD_tone.jsonl \
  --output data/iemocap_acoustics.jsonl
```

Add `--phonetic-alignment` for word and phone timestamps. This requires Montreal Forced Aligner and its dictionary and acoustic model. The defaults are `english_us_mfa` and `english_mfa`. Use `--help` to change them or select different input fields.

## Test splits and dataset utilities

To reserve IEMOCAP Session 05 for testing and normalize the labels in the test file, run these commands on a JSONL file containing all sessions.

```bash
python -m preprocessing.iemocap.split data/iemocap.jsonl data/train.jsonl data/test.jsonl
python -m preprocessing.normalize_emotion_labels data/test.jsonl data/test_normalized.jsonl
```

The [IEMOCAP](../preprocessing/iemocap/clean_test_audio.py) and [MELD](../preprocessing/meld/clean_test_audio.py) test cleaners locate speech and write timestamped records. Run `python -m preprocessing.iemocap.clean_test_audio --help` or `python -m preprocessing.meld.clean_test_audio --help` to see the input paths.

[mer_dataset.py](../preprocessing/loaders/mer_dataset.py) and [ravdess_dataset.py](../preprocessing/loaders/ravdess_dataset.py) provide standalone dataset loaders. The MER loaders use pandas to read Track 1 labels. Video loading also needs Decord and torchvision.

You can list several datasets in one manifest. If you also need a single JSONL file, [join_datasets.py](../preprocessing/join_datasets.py) rewrites their `audio_path` values relative to a common directory.

```bash
python -m preprocessing.join_datasets --manifest data/train.json --audio-root data \
  --output data/combined.jsonl --output-config data/combined.json
```
