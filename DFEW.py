import os
import torch
import pandas as pd
import numpy as np
import random
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as F
from transformers import AutoProcessor
from PIL import Image
# Assuming this exists in your project
from my_affectgpt.emo_utils.emo_config import UnifiedEmotionConfig

try:
    from decord import VideoReader, cpu
except ImportError:
    print("Warning: Decord not installed. Video loading will fail.")

class DFEWDataset_Video(Dataset):
    def __init__(self, root_dir, split='train', num_frames=16):
        """
        Args:
            root_dir (str): Root path containing 'Clip/' folder and CSVs.
            split (str): 'train' or 'test'.
            num_frames (int): Frames to sample (default 16).
            fold (int): DFEW uses 5-fold CV. Specify which fold csv to load if using raw split files.
                        (Ignored if you have a single merged 'train.csv').
        """
        self.root_dir = root_dir
        self.split = split.lower()
        self.num_frames = num_frames
        
        # 1. Setup Processor (CLIP)
        self.processor = AutoProcessor.from_pretrained("openai/clip-vit-large-patch14")

        # 2. Define CSV Paths
        # DFEW typically uses 5 folds. Adjust logic below to match your CSV names.
        # Example: 'set_1_train.csv', 'set_1_test.csv'
        if self.split == 'train':
            csv_filename = "train_set_1.csv" # Or just 'train.csv' if you merged them
        elif self.split == 'test' or self.split == 'eval':
            csv_filename = "test_set_1.csv" # Or 'test.csv'
        else:
            raise ValueError("Split must be 'train' or 'test'")

        self.csv_path = os.path.join(self.root_dir, csv_filename)
        
        # 3. Define Video Directory
        # Standard DFEW structure puts videos in a 'Clip' folder
        self.video_folder = root_dir

        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"CSV file not found at: {self.csv_path}")

        # Load Data
        # DFEW csvs often lack headers or use specific ones. 
        # We assume columns: [video_id, label] or similar.
        self.data = pd.read_csv(self.csv_path)

    def __len__(self):
        return len(self.data)

    def augment_clip_numpy(self, frames):
        """
        Applies consistent augmentation across a sequence of frames.
        """
        T, H, W, C = frames.shape

        # Sample params ONCE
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
            x = torch.from_numpy(f).permute(2, 0, 1).float() / 255.0
            x = F.resized_crop(x, top, left, crop_h, crop_w, size=(H, W))
            x = F.rotate(x, angle)
            if do_flip: x = F.hflip(x)
            x = F.adjust_brightness(x, brightness)
            x = F.adjust_contrast(x, contrast)
            x = (x.clamp(0, 1) * 255).byte()
            x = x.permute(1, 2, 0).numpy()
            out.append(x)

        return np.stack(out, axis=0)

    def __getitem__(self, idx):
        attempts = 0
        while attempts < 10:
            try:
                if torch.is_tensor(idx):
                    idx = idx.tolist()

                row = self.data.iloc[idx]
                
                # 1. Parse File Name
                # DFEW usually has integer IDs in CSV (e.g., 1, 345) -> needs mapping to "00001.mp4"
                # Adjust column name 'video_name' based on your actual CSV header
                if 'video_name' in row:
                    raw_name = row['video_name']
                else:
                    # Fallback: assume first column is ID if no header
                    raw_name = row[0] 

                # Format as 5-digit string if it's an integer
                file_name_str = raw_name
                video_filename = f"{file_name_str}.mp4"
                video_path = os.path.join(self.video_folder, video_filename)

                # 2. Load Video
                vr = VideoReader(video_path, ctx=cpu(0))
                total_frames = len(vr)
                if total_frames <= 0:
                    raise ValueError("Empty video")

                num_frames = self.num_frames
                segments = np.linspace(0, total_frames, num_frames + 1)

                indices = [
                    np.random.randint(int(segments[i]), max(int(segments[i+1]), int(segments[i]) + 1))
                    for i in range(num_frames)
                ]

                video_data = vr.get_batch(indices).numpy()
                # video_data = [Image.fromarray(video_data[idx, :, :, :]).convert('RGB') for idx in range(num_frames)]
                
                # 4. Parse Label
                # DFEW labels are usually integers 1-7 or 0-6.
                # Adjust column name 'label' based on your actual CSV header
                if 'label' in row:
                    label_raw = row['label']
                else:
                    label_raw = row[1] # Fallback to 2nd column

                # Use Config mapper if available, otherwise pass raw int
                # DFEW is usually: 0:Happy, 1:Sad, 2:Neutral, 3:Angry, 4:Surprise, 5:Disgust, 6:Fear
                try:
                    label = UnifiedEmotionConfig.map_DFEW(label_raw)
                except AttributeError:
                    # If map_DFEW doesn't exist, assume raw int is correct
                    label = int(label_raw) - 1 # Adjust if dataset is 1-indexed (DFEW raw is often 1-7)

                return {"inputs": video_data, "emotion_label": label}

            except Exception as e:
                # print(f"Warning: Failed to load index {idx} ({e}). Retrying...")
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
        labels = []
        for i in range(len(self.data)):
            # Replicate getitem logic loosely
            row = self.data.iloc[i]
            label_raw = row['label'] if 'label' in row else row[1]
            try:
                l = UnifiedEmotionConfig.map_DFEW(label_raw)
            except:
                l = int(label_raw) - 1
            labels.append(l)
        return labels

    def collate_fn(self, batch):
        inputs = [item["inputs"] for item in batch]
        labels = torch.tensor([item["emotion_label"] for item in batch], dtype=torch.long)
        # videos = []
        # for frames in inputs:
        #     frames = self.augment_clip_numpy(frames)
        #     videos.append(frames)
        # text = ['<|AUDIO|>' for _ in range(len(inputs))]
        # breakpoint()
        processed = self.processor(
            inputs,
            return_tensors="pt", 
            # padding=True 
        )
        # input_features = processed["input_features"]
        input_features = processed["pixel_values"]


        return {
            "video": input_features,             # (B, T)
            "labels": labels             # (B,)
    }

# --- Usage Example ---
if __name__ == "__main__":
    # Example Directory Structure:
    # ./DFEW/set_1_train.csv
    # ./DFEW/Clip/00001.mp4 ...
    
    try:
        dataset = DFEWDataset_Video(root_dir='./DFEW/', split='train', fold=1)
        print(f"Dataset size: {len(dataset)}")

        loader = DataLoader(dataset, batch_size=4, collate_fn=dataset.collate_fn)
        
        for batch in loader:
            print(f"Video Shape: {batch['video'].shape}")
            print(f"Labels: {batch['labels']}")
            break
    except Exception as e:
        print(e)