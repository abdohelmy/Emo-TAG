import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
import torch

from preprocessing.common.io import trim_grid
from preprocessing.common.tone import extract_meld_tones
from preprocessing.iemocap.prepare_audio import collect_iemocap_items
from preprocessing.iemocap.sessions import select_records
from preprocessing.iemocap.split import split


def test_iemocap_split_from_session_to_jsonl(tmp_path):
    for number in [1, 5]:
        folder = tmp_path / f"Session{number}" / "dialog" / "EmoEvaluation"
        folder.mkdir(parents=True)
        stem = f"Ses0{number}F_impro01"
        (folder / f"{stem}.txt").write_text(f"[0 - 1] {stem}_F001 neu [2,3,4]\n")
    assert [r["session"] for r in collect_iemocap_items(tmp_path, "train")] == ["Session1"]
    assert [r["session"] for r in collect_iemocap_items(tmp_path, "test")] == ["Session5"]
    records = [
        {"id": x["utt_id"], "split": "train", "event": {"split": "train"}}
        for x in collect_iemocap_items(tmp_path)
    ]
    source, train, test = [tmp_path / name for name in ("all", "train", "test")]
    source.write_text("".join(json.dumps(r) + "\n" for r in records))
    split(source, train, test)
    assert list(select_records(records, "train")) == [json.loads(train.read_text())]
    assert list(select_records(records, "test")) == [json.loads(test.read_text())]
    assert json.loads(test.read_text())["event"]["split"] == "test"


def test_trim_grid_preserves_exact_cut_limit():
    assert trim_grid(0.31, [0.05, 0.18, 0.18, 0.55]) == [0.05, 0.18, 0.31]
    assert trim_grid(0, [0.05]) == []


@pytest.mark.parametrize("batch_failure", [False, True])
def test_qwen_preserves_row_order_and_restores_padding(batch_failure):
    tokenizer = Mock(padding_side="right", pad_token=None, pad_token_id=None, eos_token="<eos>")
    tokenizer.apply_chat_template.side_effect = lambda messages, **kw: messages[1][
        "content"
    ].splitlines()[-1]

    def tokenize(prompts, **kwargs):
        if len(prompts) > 1:
            assert (
                kwargs["padding"]
                and tokenizer.padding_side == "left"
                and tokenizer.pad_token == "<eos>"
            )
        return {"input_ids": torch.tensor([[0, int(p)] for p in prompts])}

    tokenizer.side_effect = tokenize
    calls = []

    def generate(input_ids, **kwargs):
        calls.append(len(input_ids))
        if batch_failure and len(input_ids) > 1:
            raise RuntimeError("batch too large")
        return torch.cat((input_ids, input_ids[:, -1:]), dim=1)

    model = Mock(device="cpu")
    model.generate.side_effect = generate
    tokenizer.batch_decode.side_effect = lambda ids, **kw: [
        json.dumps({"tone": str(i.item())}) for i in ids
    ]
    results = extract_meld_tones(
        [("1", "happy"), ("", "sad"), ("2", "happy")], model, tokenizer, 32
    )
    assert [r["tone"] for r in results] == ["1", "", "2"]
    assert results[1]["reason"] == "empty_flamingo_raw"
    assert calls == ([2, 1, 1] if batch_failure else [2])
    assert tokenizer.padding_side == "right" and tokenizer.pad_token is None


def test_meld_keeps_gold_transcript_and_logs_rejected_tones(tmp_path, monkeypatch):
    meld = pytest.importorskip("preprocessing.meld.annotate_tone")
    source = tmp_path / "in.jsonl"
    source.write_text(
        "".join(
            json.dumps(
                dict(
                    id=i,
                    split="train",
                    audio_path=f"{i}.wav",
                    utterance="Hello",
                    emotion="happy",
                    start=0.1,
                    end=1,
                    cleaning_mode="continuous_crop",
                    speech_start_original_audio=2,
                    speech_end_original_audio=2.9,
                )
            )
            + "\n"
            for i in range(3)
        )
    )
    for name in ("load_flamingo_next", "load_tone_extractor_llm"):
        monkeypatch.setattr(meld, name, Mock(return_value=(object(), object())))
    monkeypatch.setattr(meld, "extract_parselmouth_features", Mock(return_value=({}, "")))
    monkeypatch.setattr(meld, "generate_flamingo_tone", Mock(return_value=("soft", "description")))
    qwen = Mock(
        side_effect=[
            [
                {"speech": "Hi", "tone": "quiet", "ok": True},
                {"speech": "Hi", "tone": "wrong tone.", "ok": True},
            ],
            [{"speech": "", "tone": "", "ok": False}],
        ]
    )
    monkeypatch.setattr(meld, "extract_meld_tones", qwen)
    meld.annotate_meld_tone_from_final_audio(
        source, qwen_batch_size=2, run_original_audio_flamingo=False
    )
    assert [len(call.args[0]) for call in qwen.call_args_list] == [2, 1]
    records = [
        json.loads(line)
        for line in (tmp_path / "meld_hybrid_pause_aware_audio_timeline.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [r["id"] for r in records] == [0, 2]
    assert '"Hello" from <|0.10|>s to <|1.00|>s, [tone] quiet' in records[0]["target_text"]
    assert "from <|2.00|>s" in records[0]["alternative_original_timeline_target"]
    assert "[tone] soft" in records[1]["target_text"]
    assert json.loads((tmp_path / "meld_tone_annotation_skipped.jsonl").read_text())["id"] == 1
    with pytest.raises(ValueError, match="outside"):
        meld.annotate_meld_tone_from_final_audio(source, split="test")


def test_acoustic_jsonl_and_alignment(tmp_path, monkeypatch):
    praat = pytest.importorskip("parselmouth")
    from preprocessing import extract_acoustic_features as extractor

    source, output = tmp_path / "raw.jsonl", tmp_path / "measurements.jsonl"
    sf.write(tmp_path / "tone.wav", 0.2 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000), 16000)
    source.write_text(
        json.dumps(
            {
                "id": "meld_train_sample",
                "dataset": "MELD",
                "split": "train",
                "audio_path": "tone.wav",
                "target_text": '[speech] <speaker1>: "Hi there" from <|0.00|>s to <|1.00|>s, [tone] steady, [emotion] neutral.',
            }
        )
        + "\ninvalid\n"
    )

    def align(command, check):
        assert (Path(command[2]) / "000000001.lab").read_text() == "Hi there\n"
        grid = praat.TextGrid(0, 1, ["words", "phones"])
        for tier, label in enumerate(["Hi", "h"], 1):
            praat.praat.call(grid, "Set interval text", tier, 1, label)
        grid.save_as_text_file(str(Path(command[5]) / "000000001.TextGrid"))

    monkeypatch.setattr(extractor.shutil, "which", lambda name: name)
    monkeypatch.setattr(extractor.subprocess, "run", align)
    extractor.main(["--input", str(source), "--output", str(output), "--phonetic-alignment"])
    row, error = map(json.loads, output.read_text().splitlines())
    assert error["id"] is None and error["source_line"] == 2
    assert row["id"] == "sample" and row["tone"] == "steady"
    assert row["features"]["rhythm"]["word_count"] == 2
    assert row["features"]["pitch"]["voiced_fraction"] > 0.9
    assert row["alignment"]["phones"] == [{"phone": "h", "start": 0, "end": 1}]
    assert row["alignment"]["words"][0]["word"] == "Hi"
    with pytest.raises(ValueError, match="different"):
        extractor.main(["--input", str(source), "--output", str(source), "--overwrite"])


def test_meld_measures_pitch_and_amplitude_perturbation(tmp_path):
    meld = pytest.importorskip("preprocessing.meld.annotate_tone")
    from preprocessing.common.acoustics import extract_features

    t = np.arange(32000) / 16000
    amplitude = 0.2 + 0.08 * np.sin(2 * np.pi * 5 * t)
    waveform = amplitude * np.sin(2 * np.pi * 220 * t + 2 * np.sin(2 * np.pi * 8 * t))
    path = tmp_path / "varying.wav"
    sf.write(path, waveform, 16000)
    measured, _ = meld.extract_parselmouth_features(path)
    reference = extract_features(path, "hello", pitch_ceiling=500)["voice_quality"]
    for field in ("jitter_local", "shimmer_local"):
        assert 0 < measured[field] == reference[field]


def test_iemocap_annotation_filters_an_older_mixed_file(tmp_path):
    from preprocessing.iemocap.annotate_tone import annotate_iemocap_tones

    source = tmp_path / "old.jsonl"
    audio = tmp_path / "clip.wav"
    sf.write(audio, np.zeros(16000), 16000)
    row = dict(
        audio_path=str(audio),
        split="train",
        utterance="Hello",
        emotion="happy",
        tone="bright",
        duration=1,
    )
    source.write_text(
        "".join(json.dumps(dict(row, id=f"Ses0{i}F_impro01_M000")) + "\n" for i in [1, 5])
    )
    annotate_iemocap_tones(
        source, tmp_path, split="test", use_flamingo=False, use_tone_extractor_llm=False
    )
    target = json.loads((tmp_path / "iemocap_test_GOLD_tone.jsonl").read_text())
    assert target["id"].startswith("Ses05") and target["split"] == "test"
    assert "[tone] bright, [emotion] happy." in target["target_text"]
