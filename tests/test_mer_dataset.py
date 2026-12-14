import numpy as np
import pytest
import soundfile as sf
import torch


@pytest.fixture
def mer(tmp_path):
    pytest.importorskip("pandas")
    from preprocessing.loaders import mer_dataset

    (tmp_path / "track1_train_disdim.csv").write_text(
        "name,discrete\nfirst,Worried\nsecond,ANGRY\n"
    )
    return mer_dataset


def test_hubert_audio_batch(mer, tmp_path, monkeypatch):
    extractor = mer.Wav2Vec2FeatureExtractor()
    monkeypatch.setattr(mer.Wav2Vec2FeatureExtractor, "from_pretrained", lambda model: extractor)
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    for name, length in [("first", 800), ("second", 1600)]:
        sf.write(audio_dir / f"{name}.wav", np.linspace(-0.5, 0.5, length), 16000)

    dataset = mer.MERDataset(tmp_path)
    first, second = dataset[0], dataset[1]
    batch = dataset.collate_fn([first, second])
    single = dataset.collate_fn([first])
    torch.testing.assert_close(batch["audio"][0, :800], single["audio"][0])
    assert batch["audio"].shape == (2, 1600)
    assert batch["audio"][0, 800:].count_nonzero() == 0
    assert batch["labels"].tolist() == dataset.get_all_labels() == [2, 6]


def test_clip_batch_preserves_sample_and_frame_order(mer, tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    from transformers import CLIPImageProcessor

    processor = CLIPImageProcessor(size={"shortest_edge": 8}, crop_size={"height": 8, "width": 8})
    monkeypatch.setattr(mer.AutoProcessor, "from_pretrained", lambda model: processor)
    dataset = mer.MERDataset_Video(tmp_path, num_frames=2)
    monkeypatch.setattr(dataset, "augment_clip_numpy", lambda frames: frames)
    frames = np.stack([np.full((16, 16, 3), x, dtype=np.uint8) for x in (0, 64, 128, 255)])
    batch = dataset.collate_fn(
        [
            {"inputs": frames[:2], "emotion_label": 2},
            {"inputs": frames[2:], "emotion_label": 6},
        ]
    )
    assert batch["video"].shape == (2, 2, 3, 8, 8)
    assert torch.all(batch["video"][:, :, 0, 0, 0].flatten().diff() > 0)
    assert batch["labels"].tolist() == [2, 6]
