import json

import numpy as np
import pytest
import soundfile as sf

from preprocessing.multispan.build import main
from preprocessing.multispan.records import infer_speaker_identity


def make_clips(root, labels, dataset="MELD"):
    source = root / "input.jsonl"
    rows = []
    for i, label in enumerate(labels):
        sr = 8000 if i == 0 else 16000
        path = root / f"{i}.wav"
        sf.write(path, np.full(sr, 0.125 * (i + 1)), sr)
        rows.append(
            {
                "dataset": dataset,
                "id": str(i),
                "audio_path": path.name,
                "split": "train",
                "target_text": f'[speech] <speaker1>: "Clip {i}" from <|0.10|>s to <|0.90|>s, [tone] quiet, [emotion] {label}.',
            }
        )
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return source, rows


def generate(source, *opts):
    output = source.parent / "examples.jsonl"
    main(["--input", str(source), "--output", str(output), "--min-duration", "0", *opts])
    return [json.loads(line) for line in output.read_text().splitlines()]


def test_overlap_mixes_samples_and_retimes_speaker_tags(tmp_path):
    source, rows = make_clips(tmp_path, ["sad", "happy", "neutral"])
    metadata = tmp_path / "speakers.json"
    metadata.write_text(
        json.dumps([{"id": r["id"], "speaker_name": s} for r, s in zip(rows, ["A", "B", "a"])])
    )
    opts = [
        "--lengths",
        "3",
        "--order",
        "sad",
        "happy",
        "neutral",
        "--speaker-metadata",
        str(metadata),
        "--overlap",
        "0.25",
        "0.25",
    ]
    (row,) = generate(source, *opts)
    wav, sr = sf.read(tmp_path / row["audio_path"])
    assert sr == 16000 and len(wav) == 40000
    np.testing.assert_allclose(
        wav[[0, 12000, 16000, 24000, 32000]], [0.125, 0.375, 0.25, 0.625, 0.375], atol=1e-4
    )
    assert row["source_ids"] == ["0", "1", "2"]
    assert row["split"] == "train" and row["overlap_secs"] == [0.25, 0.25]
    assert row["target_text"].count("<speaker1>") == 2
    assert '<speaker2>: "Clip 1" from <|0.85|>s to <|1.65|>s' in row["target_text"]
    assert '<speaker1>: "Clip 2" from <|1.60|>s to <|2.40|>s' in row["target_text"]
    assert generate(source, *opts) == [row]


def test_sources_are_consumed_once_and_duration_limit_is_enforced(tmp_path):
    source, _ = make_clips(tmp_path, ["happy"] * 6)
    rows = generate(source, "--lengths", "2", "--overlap", "0.5", "0.5")
    assert sorted(i for r in rows for i in r["source_ids"]) == list("012345")
    output = tmp_path / "examples.jsonl"
    before = output.read_bytes()
    with pytest.raises(ValueError, match="No examples"):
        generate(source, "--max-duration", "0.8", "--max-tries", "2")
    assert output.read_bytes() == before


@pytest.mark.parametrize("silence_length,assembly", [(0.8, "single"), (0.25, "two_part")])
def test_recorded_gap_checks_audio_and_partition(tmp_path, silence_length, assembly):
    source, _ = make_clips(tmp_path, ["sad", "happy"])
    sf.write(tmp_path / "quiet.wav", np.zeros(8000), 8000)
    debug = tmp_path / "debug.jsonl"

    def gap(split, audio):
        return (
            json.dumps(
                {
                    "dataset": "MELD",
                    "split": split,
                    "original_audio_path": audio,
                    "gap": {"start": 0, "end": silence_length, "class": "silence"},
                }
            )
            + "\n"
        )

    opts = [
        "--mode",
        "concat",
        "--gap",
        "0.4",
        "0.4",
        "--silence-debug",
        str(debug),
        "--order",
        "sad",
        "happy",
        "--max-tries",
        "2",
    ]
    debug.write_text(gap("test", "quiet.wav"))
    with pytest.raises(ValueError, match="No recorded silence"):
        generate(source, *opts)
    debug.write_text(gap("train", "0.wav"))
    with pytest.raises(ValueError, match="No examples"):
        generate(source, *opts)
    debug.write_text(gap("train", "quiet.wav"))
    (row,) = generate(source, *opts)
    assert row["concat_gap_sources"][0]["assembly_mode"] == assembly
    assert row["concat_gap_secs"] == [0.4]
    assert "from <|1.50|>s to <|2.30|>s" in row["target_text"]
    wav, _ = sf.read(tmp_path / row["audio_path"])
    assert not np.any(wav[16000:22400])


def test_synthetic_gaps_transitions_and_fixed_count(tmp_path):
    source, _ = make_clips(tmp_path, ["happy", "sad"], dataset="EmoV_DB")
    opts = [
        "--mode",
        "concat",
        "--gap",
        "0.2",
        "0.2",
        "--lengths",
        "2",
        "--transition",
        "happy",
        "sad",
        "--count",
        "2",
        "--target-format",
        "structured",
        "--noise-probability",
        "1",
    ]
    rows = generate(source, *opts)
    assert len(rows) == 2
    assert all(row["source_emotions"] == ["happy", "sad"] for row in rows)
    assert rows[0]["concat_gap_sources"][0]["gap_type"] == "low_level_noise"
    assert generate(source, *opts) == rows


def test_session_overrides_old_train_label(tmp_path):
    source, rows = make_clips(tmp_path, ["happy", "sad", "happy"], dataset="IEMOCAP")
    for record, session in zip(rows, [1, 2, 5]):
        record["id"] = f"Ses0{session}F_impro01_M000"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="multiple splits"):
        generate(source)
    (row,) = generate(source, "--split", "train")
    assert set(row["source_ids"]) == {r["id"] for r in rows[:2]}
    assert infer_speaker_identity(rows[0], "session") == "IEMOCAP:Ses01:M"
