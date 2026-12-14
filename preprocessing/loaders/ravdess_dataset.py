"""Read RAVDESS speech metadata from the WAV files in each Actor_* directory."""

import os

import torch
from torch.utils.data import Dataset

from preprocessing.loaders.labels import UnifiedEmotionConfig


class RAVDESSDataset(Dataset):
    """Index speech clips using the emotion and actor codes in each file name."""

    # These are the eight source classes. Training merges calm and neutral.
    EMOTION_MAP = {
        "01": 0,  # Neutral
        "02": 1,  # Calm
        "03": 2,  # Happy
        "04": 3,  # Sad
        "05": 4,  # Angry
        "06": 5,  # Fearful
        "07": 6,  # Disgust
        "08": 7,  # Surprised
    }

    ID_TO_EMOTION = {v: k for k, v in EMOTION_MAP.items()}

    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.data = []

        self._parse_dataset()

    def _parse_dataset(self):
        print(f"Scanning RAVDESS speech data in: {self.root_dir}...")

        if not os.path.exists(self.root_dir):
            raise FileNotFoundError(f"Directory not found: {self.root_dir}")

        for actor_dir in os.listdir(self.root_dir):
            if not actor_dir.startswith("Actor_"):
                continue

            actor_path = os.path.join(self.root_dir, actor_dir)

            for filename in os.listdir(actor_path):
                if not filename.endswith(".wav"):
                    continue

                parts = filename[:-4].split("-")
                if len(parts) != 7:
                    continue

                # Modality, vocal channel, emotion, intensity, statement, repetition, actor.
                _, channel, emotion, intensity, _, _, actor_id = parts
                if channel != "01":  # Channel 02 contains songs.
                    continue

                self.data.append(
                    {
                        "path": os.path.join(actor_path, filename),
                        "emotion_raw": emotion,
                        "emotion_label": UnifiedEmotionConfig.map_ravdess(emotion),
                        "intensity": int(intensity),
                        "actor_id": int(actor_id),
                        "gender": "female" if int(actor_id) % 2 == 0 else "male",
                    }
                )

        print(f"Loaded {len(self.data)} speech samples.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        sample = self.data[idx]

        return {
            "path": sample["path"],
            "emotion_label": torch.tensor(sample["emotion_label"], dtype=torch.long),
            "intensity": torch.tensor(sample["intensity"], dtype=torch.long),
            "actor_id": sample["actor_id"],
            "gender": sample["gender"],
        }

    def get_all_labels(self):
        return [sample["emotion_label"] for sample in self.data]


if __name__ == "__main__":
    dataset = RAVDESSDataset(root_dir="./RAVDESS")
    if len(dataset):
        sample = dataset[0]
        print(f"Path: {sample['path']}")
        print(f"Emotion label: {sample['emotion_label']} (raw: {dataset.data[0]['emotion_raw']})")
        print(f"Intensity: {'Strong' if sample['intensity'] == 2 else 'Normal'}")
        print(f"Gender: {sample['gender']}")
