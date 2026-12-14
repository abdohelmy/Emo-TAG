import pytest

from training.mtag.annotations import (
    extract_emotions_from_text,
    extract_timestamp_spans,
    make_timestamp_tokens,
    normalize_emotion_label,
    round_timestamp_half_up,
)
from training.mtag.collator import QwenAudioCollator


def test_multiple_spans_keep_order():
    text = ('[speech] <speaker1>: "first" from <|0.00|>s to <|1.25|>s, '
            '[tone] quiet, [emotion] neutral. '
            '[speech] <speaker2>: "second" from <|1.50|>s to <|2.00|>s, '
            '[tone] loud, [emotion] anger.')
    assert extract_emotions_from_text(text) == ['neutral', 'anger']
    assert extract_timestamp_spans(text) == [(0.0, 1.25), (1.5, 2.0)]


def test_timestamp_grid_and_label_normalization():
    assert round_timestamp_half_up(0.125, 0.25) == 0.25
    assert make_timestamp_tokens(0.5, 0.25) == ['<|0.00|>', '<|0.25|>', '<|0.50|>']
    assert normalize_emotion_label('ang') == 'anger'


@pytest.mark.parametrize('audio_id', [123, 456])
def test_audio_expansion_preserves_target_alignment(audio_id):
    mapping = QwenAudioCollator._align_unexpanded_to_processed(
        [1, audio_id, 2, 3], [1, audio_id, audio_id, audio_id, 2, 3],
        [2, 3, 4, 5, 6, 7], audio_id,
    )
    assert mapping == {0: 2, 1: 3, 2: 6, 3: 7}
    with pytest.raises(ValueError, match='differ outside'):
        QwenAudioCollator._align_unexpanded_to_processed([1, audio_id, 2], [1, audio_id, 9], [0, 1, 2], audio_id)
