"""Audio and video datasets for the MER Track 1 discrete emotion task."""

import os
import random

import librosa
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoProcessor, Wav2Vec2FeatureExtractor

from preprocessing.loaders.labels import UnifiedEmotionConfig


class _MERTrack1(Dataset):
    """Both development and test samples use the Track 1 test annotations."""

    def __init__(self, root_dir, split):
        self.root_dir = root_dir
        self.split = split.lower()
        if self.split not in {"train", "dev", "test"}:
            raise ValueError("Split must be one of 'train', 'dev', or 'test'")

        filename = "track1_train_disdim.csv" if self.split == "train" else "track1_test_dis.csv"
        self.csv_path = os.path.join(root_dir, filename)
        self.data = pd.read_csv(self.csv_path)

    def __len__(self):
        return len(self.data)

    def get_all_labels(self):
        return [UnifiedEmotionConfig.map_MER(str(x).lower()) for x in self.data["discrete"]]

    def _sample(self, idx):
        if torch.is_tensor(idx):
            idx = idx.item()
        row = self.data.iloc[idx]
        return row["name"], UnifiedEmotionConfig.map_MER(str(row["discrete"]).lower())


class MERDataset(_MERTrack1):
    """Load 16 kHz mono WAV files from the audio subdirectory for HuBERT."""

    EMOTION_MAP = UnifiedEmotionConfig.MER_LABEL_MAP
    SENTIMENT_MAP = {"neutral": 0, "positive": 1, "negative": 2}

    def __init__(self, root_dir, split="train"):
        super().__init__(root_dir, split)
        self.audio_folder = os.path.join(root_dir, "audio")
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(
            "TencentGameMate/chinese-hubert-large"
        )

    def __getitem__(self, idx):
        name, label = self._sample(idx)
        path = os.path.join(self.audio_folder, f"{name}.wav")
        audio, _ = librosa.load(path, sr=16000, mono=True)
        return {"emotion_label": torch.tensor(label, dtype=torch.long), "audio": audio}

    def collate_fn(self, batch):
        processed = self.processor(
            [item["audio"] for item in batch],
            sampling_rate=16000,
            padding=True,
            # Exclude padding from the per-clip mean and variance.
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "audio": processed["input_values"],
            "labels": torch.tensor([item["emotion_label"] for item in batch], dtype=torch.long),
        }


class MERDataset_Video(_MERTrack1):
    """Sample uniformly spaced frames from MP4 files alongside the Track 1 CSV."""

    def __init__(self, root_dir, split="train", num_frames=16):
        super().__init__(root_dir, split)
        self.num_frames = num_frames
        self.video_folder = root_dir
        self.processor = AutoProcessor.from_pretrained("openai/clip-vit-large-patch14")

    def augment_clip_numpy(self, frames):
        """Use the same spatial and color transforms for every frame in a clip."""
        from torchvision.transforms import functional as F

        _, height, width, _ = frames.shape
        scale = random.uniform(0.9, 1.0)
        crop_h, crop_w = int(height * scale), int(width * scale)
        top = random.randint(0, height - crop_h)
        left = random.randint(0, width - crop_w)

        angle = random.uniform(-5, 5)
        do_flip = random.random() < 0.5
        brightness = random.uniform(0.9, 1.1)
        contrast = random.uniform(0.9, 1.1)

        out = []

        for frame in frames:
            x = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0

            x = F.resized_crop(x, top, left, crop_h, crop_w, size=(height, width))
            x = F.rotate(x, angle)

            if do_flip:
                x = F.hflip(x)

            x = F.adjust_brightness(x, brightness)
            x = F.adjust_contrast(x, contrast)

            x = (x.clamp(0, 1) * 255).byte()
            x = x.permute(1, 2, 0).numpy()

            out.append(x)

        return np.stack(out, axis=0)

    def __getitem__(self, idx):
        from decord import VideoReader, cpu

        # A corrupt clip can be replaced by another sample during training.
        for _ in range(10):
            name, label = self._sample(idx)
            path = os.path.join(self.video_folder, f"{name}.mp4")
            try:
                reader = VideoReader(path, ctx=cpu(0))
                if not len(reader):
                    raise ValueError("Empty video")
                indices = np.linspace(0, len(reader) - 1, self.num_frames).astype(int)
                frames = reader.get_batch(indices)
                # Decord exposes asnumpy() on its native arrays and numpy() on torch tensors.
                video = frames.asnumpy() if hasattr(frames, "asnumpy") else frames.numpy()
                return {"inputs": video, "emotion_label": label}
            except Exception as error:
                # Decord backends raise different exceptions for unreadable files.
                last_error = f"{path}: {error}"
                idx = random.randrange(len(self.data))

        print(f"Failed to load 10 videos. Returning zeros. Last error: {last_error}")
        return {
            "inputs": np.zeros((self.num_frames, 224, 224, 3), dtype=np.uint8),
            "emotion_label": 0,
        }

    def collate_fn(self, batch):
        clips = [self.augment_clip_numpy(item["inputs"]) for item in batch]
        frames = [frame for clip in clips for frame in clip]
        pixels = self.processor(images=frames, return_tensors="pt")["pixel_values"]
        return {
            "video": pixels.unflatten(0, (len(batch), self.num_frames)),
            "labels": torch.tensor([item["emotion_label"] for item in batch], dtype=torch.long),
        }
