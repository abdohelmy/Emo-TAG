import os
import torch
import pandas as pd
from torch.utils.data import Dataset
from my_affectgpt.emo_utils.emo_config import UnifiedEmotionConfig
import librosa
from torch.utils.data import DataLoader
from transformers import AutoProcessor
from transformers import (
    Wav2Vec2FeatureExtractor,
    HubertModel,
)
from PIL import Image

# import torchaudio
class MERDataset(Dataset):
    """
    PyTorch Dataset for MELD (Multimodal EmotionLines Dataset).
    
    Structure:
    - Reads annotations from {split}_sent_emo.csv
    - Constructs paths to video files in {split}_splits/
    - Maps string labels (Emotion/Sentiment) to integers.
    """

    # Standard MELD Emotion Labels
    EMOTION_MAP = {
        'neutral': 0,
        'surprise': 1,
        'worried': 2,
        'sad': 3,
        'happy': 4,
        'disgust': 5,
        'angry': 6
    }

    # Standard MELD Sentiment Labels
    SENTIMENT_MAP = {
        'neutral': 0,
        'positive': 1,
        'negative': 2
    }

    def __init__(self, root_dir, split='train'):
        """
        Args:
            root_dir (str): Path to the folder containing the CSVs and split folders.
            split (str): 'train', 'dev', or 'test'.
        """
        self.root_dir = root_dir
        self.split = split.lower()
        # self.processor = AutoProcessor.from_pretrained(
        #     "zhifeixie/Audio-Reasoner", 
        #     trust_remote_code=True
        # )
        # self.processor = AutoProcessor.from_pretrained("TencentGameMate/chinese-hubert-large")
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained("TencentGameMate/chinese-hubert-large")
        if self.split not in ['train', 'dev', 'test']:
            raise ValueError("Split must be one of 'train', 'dev', or 'test'")

        # Define file paths based on the standard MELD structure
        if split == 'train':
            self.csv_path = os.path.join(self.root_dir, "track1_train_disdim.csv")
        elif split == 'dev' or split == 'test':
            self.csv_path = os.path.join(self.root_dir, "track1_test_dis.csv")
        # self.video_folder = os.path.join(self.root_dir, f"{self.split}_splits")
        self.audio_folder = os.path.join(self.root_dir, "audio")

        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"CSV file not found at: {self.csv_path}")
        
        # Load CSV
        # 'Sr No.' is often the index, but we don't rely on it.
        self.data = pd.read_csv(self.csv_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        row = self.data.iloc[idx]

        # 1. Parse Text Data
        file_name = row['name']
        
        # 2. Parse Identifiers (needed for file naming)
        label = row['discrete']

        # 3. Construct Audio File Path
        audio_filename = f"{file_name}.wav"
        audio_path = os.path.join(self.audio_folder, audio_filename)

        # 4. Parse Labels
        # Some versions of CSV might have slight variations in casing, so we .lower() safely
        emotion_raw = row['discrete'].lower() if isinstance(row['discrete'], str) else row['discrete']
        

        # Map to integers
        emotion_label = UnifiedEmotionConfig.map_MER(emotion_raw)
        # waveform, sample_rate = torchaudio.load(audio_path)
        # breakpoint()
        audio, sr = librosa.load(
            audio_path,
            sr=16000,     # resample to 16 kHz (Qwen expects this)
            mono=True     # force mono
        )
        # breakpoint()

        # 5. Return Sample Dictionary
        # breakpoint()

        sample = {
            'emotion_label': torch.tensor(emotion_label, dtype=torch.long),
            'audio': audio,
        }

        # Optional: Add logic here to load audio/video tensors if you have torchaudio/torchvision
        # e.g., sample['audio'] = torchaudio.load(video_path)

        return sample
        
    def get_all_labels(self):
        """
        Efficiently extracts all labels for WeightedRandomSampler.
        """
        # 1. Get the raw column of strings (e.g., 'neutral', 'joy')
        return [UnifiedEmotionConfig.map_meld(x) for x in self.data['discrete']]
    def collate_fn(self, batch):
        # Extract audio tensors
        audios = [item["audio"] for item in batch]
        labels = torch.tensor([item["emotion_label"] for item in batch], dtype=torch.long)
        text = ['<|AUDIO|>' for _ in range(len(audios))]
        processed = self.processor(
            text = text,
            audio=audios, 
            sampling_rate=16000,
            return_tensors="pt", 
            padding=True 
        )
        

        input_features = processed["input_features"]


        return {
            "audio": input_features,             # (B, T)
            "labels": labels             # (B,)
    }


import os
import torch
import pandas as pd
import numpy as np
import random
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as F
from transformers import AutoProcessor

# Assuming this exists in your project
from my_affectgpt.emo_utils.emo_config import UnifiedEmotionConfig

try:
    from decord import VideoReader, cpu
except ImportError:
    print("Warning: Decord not installed. Video loading will fail.")

class MERDataset_Video(Dataset):
    def __init__(self, root_dir, split='train', num_frames=16):
        """
        Args:
            root_dir (str): Path to folder containing 'track1_*.csv' and the 'video' folder.
            split (str): 'train', 'dev', or 'test'.
            num_frames (int): Number of frames to sample (default 16).
        """
        self.root_dir = root_dir
        self.split = split.lower()
        self.num_frames = num_frames
        
        # 1. Setup Processor (CLIP)
        self.processor = AutoProcessor.from_pretrained("openai/clip-vit-large-patch14")

        if self.split not in ['train', 'dev', 'test']:
            raise ValueError("Split must be one of 'train', 'dev', or 'test'")

        # 2. Define CSV paths
        if self.split == 'train':
            self.csv_path = os.path.join(self.root_dir, "track1_train_disdim.csv")
        elif self.split == 'dev' or self.split == 'test':
            self.csv_path = os.path.join(self.root_dir, "track1_test_dis.csv")
        
        # 3. Define Video Directory
        # self.video_folder = os.path.join(self.root_dir, "video") #change accordingly
        self.video_folder = self.root_dir #change accordingly

        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"CSV file not found at: {self.csv_path}")
        
        self.data = pd.read_csv(self.csv_path)

    def __len__(self):
        return len(self.data)

    def augment_clip_numpy(self, frames):
        """
        Applies consistent augmentation across a sequence of frames.
        frames: np.ndarray (T, H, W, C), uint8
        returns: np.ndarray (T, H, W, C)
        """
        T, H, W, C = frames.shape

        # Sample params ONCE for the whole clip to keep temporal consistency
        scale = random.uniform(0.9, 1.0)
        crop_h, crop_w = int(H * scale), int(W * scale)
        top = random.randint(0, H - crop_h)
        left = random.randint(0, W - crop_w)

        angle = random.uniform(-5, 5)
        do_flip = random.random() < 0.5
        brightness = random.uniform(0.9, 1.1)
        contrast   = random.uniform(0.9, 1.1)

        out = []

        for f in frames:
            # Convert to torch (C, H, W) for transforms
            x = torch.from_numpy(f).permute(2, 0, 1).float() / 255.0

            x = F.resized_crop(x, top, left, crop_h, crop_w, size=(H, W))
            x = F.rotate(x, angle)

            if do_flip:
                x = F.hflip(x)

            x = F.adjust_brightness(x, brightness)
            x = F.adjust_contrast(x, contrast)

            # Back to numpy (H, W, C)
            x = (x.clamp(0, 1) * 255).byte()
            x = x.permute(1, 2, 0).numpy()

            out.append(x)

        return np.stack(out, axis=0)

    def __getitem__(self, idx):
        attempts = 0
        # Retry logic for missing or corrupt videos
        while attempts < 10:
            try:
                if torch.is_tensor(idx):
                    idx = idx.tolist()

                row = self.data.iloc[idx]
                
                # 1. Parse File Name
                file_name = row['name']
                video_filename = f"{file_name}.mp4"
                video_path = os.path.join(self.video_folder, video_filename)

                # 2. Load Video using Decord
                # ctx=cpu(0) is crucial for DataLoader multiprocessing compatibility
                vr = VideoReader(video_path, ctx=cpu(0))
                
                total_frames = len(vr)
                if total_frames <= 0: raise ValueError("Empty video")
                
                # 3. Uniform Sampling
                indices = np.linspace(0, total_frames - 1, self.num_frames).astype(int)
                video_data = vr.get_batch(indices).numpy() # (T, H, W, C)
                # video_data = [Image.fromarray(video_data[idx, :, :, :]).convert('RGB') for idx in range(num_frames)]

                # 4. Parse Label
                emotion_raw = row['discrete'].lower() if isinstance(row['discrete'], str) else row['discrete']
                label = UnifiedEmotionConfig.map_MER(emotion_raw)

                return {"inputs": video_data, "emotion_label": label}

            except Exception as e:
                # If loading fails, retry with a random sample
                # print(f"Warning: Failed to load {video_path if 'video_path' in locals() else idx} ({e}). Retrying...")
                idx = random.randint(0, len(self.data) - 1)
                attempts += 1

        print("Critical: Failed to load 10 consecutive videos. Returning zeros.")
        return {
            "inputs": np.zeros((self.num_frames, 224, 224, 3), dtype=np.uint8), 
            "emotion_label": 0
        }

    def get_all_labels(self):
        """
        Efficiently extracts all labels for WeightedRandomSampler.
        """
        return [UnifiedEmotionConfig.map_MER(str(x).lower()) for x in self.data['discrete']]

    def collate_fn(self, batch):
        # 1. Extract inputs and labels
        inputs = [item["inputs"] for item in batch]
        labels = torch.tensor([item["emotion_label"] for item in batch], dtype=torch.long)
        
        # 2. Augment
        videos = []
        for frames in inputs:
            frames = self.augment_clip_numpy(frames)
            videos.append(frames)

        # 3. Process with CLIP
        processed = self.processor(
            videos=videos,
            return_tensors="pt", 
            padding=True
        )
        
        # CLIP processor returns 'pixel_values'
        pixel_values = processed["pixel_values"]

        return {
            "video": pixel_values,      # (B, T, C, H, W)
            "labels": labels            # (B,)
        }

# --- Usage Example ---
if __name__ == "__main__":
    try:
        # Example root dir structure:
        # ./MER/track1_train_disdim.csv
        # ./MER/video/sample_video.mp4
        
        dataset = MERDataset_Video(root_dir='./MER/', split='train')
        print(f"Dataset size: {len(dataset)}")

        loader = DataLoader(
            dataset,
            batch_size=4,
            collate_fn=dataset.collate_fn,
            num_workers=0
        )
        
        print("Iterating...")
        for batch in loader:
            video = batch["video"]      # Expected: (B, T, 3, 224, 224) depending on CLIP model
            labels = batch["labels"]    # (B,)
            print(f"Video Shape: {video.shape}, Labels: {labels}")
            break
            
    except Exception as e:
        print(f"Error during test run: {e}")
# --- Usage Example ---
if __name__ == "__main__":
    # Example directory: ./MELD_dataset/
    # Inside should be: train_sent_emo.csv, train_splits/ folder, etc.
    
    # try:
        dataset = MERDataset(root_dir='./MER/', split='train')
        print(f"Dataset size: {len(dataset)}")

        # Fetch one sample
        # sample = dataset[0]
        loader = DataLoader(
            dataset,
            batch_size=8,
            # sampler=sampler,
            collate_fn=dataset.collate_fn,
            num_workers=0
                    )
        for epoch in range(5):
            for batch in loader:
                breakpoint()
                audio = batch["audio"].cuda()          # (B, T)
                labels = batch["labels"].cuda() 


        # print("\n--- Sample 0 ---")
        # print(f"Text: {sample['text']}")
        # print(f"Emotion Label: {sample['emotion_label']} (Key: {dataset.EMOTION_MAP})")
        # print(f"Video Path: {sample['video_path']}")
        
        # Verify if video file actually exists
    #     if os.path.exists(sample['video_path']):
    #         print("Video file found.")
    #     else:
    #         print("Video file missing (check dataset path).")
            
    # except Exception as e:
    #     print(f"Error initializing dataset: {e}")

