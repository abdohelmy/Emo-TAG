import json
import sys
from inspect import signature
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from preprocessing.common.alignment import (
    extract_word_intervals_from_alignment,
    get_speech_timestamps_silero,
    token_edit_operation_counts,
    tokenize_text,
)
from preprocessing.common.io import find_vad_gaps_inside_span, load_wav_mono, write_wav
from preprocessing.common.tone import clean_tone_description
from preprocessing.iemocap import clean_test_audio as clean_iemocap_test_audio
from preprocessing.normalize_emotion_labels import fix_jsonl


def test_cleaner_paths_reach_dataset_builders(monkeypatch, tmp_path):
    pytest.importorskip("pandas")
    from preprocessing.meld import clean_test_audio as clean_meld_test_audio

    cases = [
        (
            clean_iemocap_test_audio,
            clean_iemocap_test_audio.build_iemocap_session5_test_vad_only_jsonl,
            {"iemocap_root": tmp_path / "IEMOCAP"},
        ),
        (
            clean_meld_test_audio,
            clean_meld_test_audio.build_meld_test_vad_only_jsonl,
            {"test_csv_path": tmp_path / "test.csv", "test_media_root": tmp_path / "MELD"},
        ),
    ]
    for module, builder, paths in cases:
        paths["output_root"] = tmp_path / "results"
        argv = [module.__file__]
        for key, path in paths.items():
            argv.extend([f"--{key}", str(path)])
        monkeypatch.setattr(sys, "argv", argv)
        bound = signature(builder).bind(**vars(module.parse_args()))
        assert paths.items() <= bound.arguments.items()


def test_label_normalization_keeps_previous_output_on_bad_input(tmp_path):
    source, target = tmp_path / "raw.jsonl", tmp_path / "normalized.jsonl"
    source.write_text('{"emotion":"ang","final_target_text":"[emotion] ang."}\n')
    fix_jsonl(source, target)
    expected = {"emotion": "anger", "final_target_text": "[emotion] anger."}
    assert json.loads(target.read_text()) == expected

    source.write_text('{"emotion":"neu"}\ninvalid\n')
    with pytest.raises(json.JSONDecodeError):
        fix_jsonl(source, target)
    assert json.loads(target.read_text()) == expected
    with pytest.raises(ValueError):
        fix_jsonl(source, source)


def test_stereo_to_mono_round_trip(tmp_path):
    source = tmp_path / "source.wav"
    output = tmp_path / "clips" / "mono.wav"
    sf.write(source, [[0.5, 0.0], [-0.5, 0.5]], 16000)
    samples, sr = load_wav_mono(source)
    write_wav(output, samples, sr)
    result, rate = sf.read(output)
    assert rate == 16000
    np.testing.assert_allclose(result, [0.25, 0.0])


def test_vad_samples_to_seconds_and_gaps(tmp_path):
    timestamps = Mock(return_value=[{"start": 0, "end": 8000}, {"start": 12000, "end": 16000}])
    intervals = get_speech_timestamps_silero(tmp_path / "clip.wav", Mock(), timestamps, Mock())
    assert intervals == [{"start": 0.0, "end": 0.5}, {"start": 0.75, "end": 1.0}]
    assert find_vad_gaps_inside_span(intervals, 0.0, 1.0) == [{"start": 0.5, "end": 0.75}]


def test_alignment_skips_words_without_usable_boundaries():
    words = [
        {"word": " Yes ", "start": 0.2501, "end": 0.6},
        {"word": "missing", "start": 1.0},
        {"word": "empty", "start": 1.1, "end": 1.1},
    ]
    assert extract_word_intervals_from_alignment({"segments": [{"words": words}]}) == [
        {"word": "Yes", "start": 0.25, "end": 0.6}
    ]


def test_transcript_check_identifies_extra_words():
    reference = tokenize_text("Don't go!")
    transcript = tokenize_text("Don't go yet.")
    edits = token_edit_operation_counts(reference, transcript)
    assert edits["insertions"] == 1
    assert edits["non_insertion_edits"] == 0


def test_tone_extraction_removes_model_markup_and_timestamps():
    text = "<think>draft</think> Final answer: [tone] soft, steady from <|0.00|>s to <|1.25|>s."
    assert clean_tone_description(text) == "soft, steady"
