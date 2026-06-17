import os
import torch
import numpy as np
import random
from torch.utils.data import Dataset
from decord import VideoReader, cpu
from transformers import AutoProcessor
from torch.utils.data import DataLoader
from collections import Counter
# Assuming you might want to map MAFW labels similarly to MELD later
# from emo_config import UnifiedEmotionConfig
from my_affectgpt.emo_utils.emo_config import UnifiedEmotionConfig
from PIL import Image

class MAFWDataset(Dataset):
    def __init__(self, label_file_path, processed_video_root, sequence_length=16):
        """
        Args:
            label_file_path: Path to 'set_single.txt' (Format: filename emotion_index)
            processed_video_root: Path to the OUTPUT_ROOT from the script above
            sequence_length: Number of frames to sample (default 16)
        """
        self.root = processed_video_root
        self.seq_len = sequence_length
        self.data = []
        
        # Initialize Processor (matches MELD class)
        self.processor = AutoProcessor.from_pretrained("openai/clip-vit-large-patch14")
        
        # Parse MAFW label file
        with open(label_file_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                # MAFW format: "00019.mp4 3" (filename label)
                if len(parts) >= 2:
                    filename = parts[0]
                    if not filename.endswith('.mp4'):
                        filename += '.mp4'
                        
                    label = parts[1]
                    self.data.append((filename, label))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        attempts = 0
        # Retry up to 10 times if a file is missing/corrupt
        while attempts < 10:
            try:
                filename, raw_label = self.data[idx]
                video_path = os.path.join(self.root, filename)
                
                # 1. Load Video using Decord
                vr = VideoReader(video_path, ctx=cpu(0))
                total_frames = len(vr)
                if total_frames <= 0:
                    raise ValueError("Empty video")

                num_frames = self.seq_len
                segments = np.linspace(0, total_frames, num_frames + 1)

                indices = [
                    np.random.randint(int(segments[i]), max(int(segments[i+1]), int(segments[i]) + 1))
                    for i in range(num_frames)
                ]

                video_data = vr.get_batch(indices).numpy()
                # video_data = [Image.fromarray(video_data[idx, :, :, :]).convert('RGB') for idx in range(num_frames)]
                
                # 4. Handle Label
                # If you have a specific mapping in UnifiedEmotionConfig for MAFW, use it here.
                # Otherwise, we use the raw integer from the txt file.
                label = UnifiedEmotionConfig.map_MAFW(raw_label) 
                # label = raw_label 

                return {"inputs": video_data, "emotion_label": label}

            except Exception as e:
                # print(f"Warning: Failed to load {filename} ({e}). Retrying...")
                # Pick a random new index and retry
                print(f"Warning: Failed to load {filename} ({e}). Retrying...")
                idx = random.randint(0, len(self.data) - 1)
                attempts += 1

        # Fallback if 10 consecutive videos fail
        print("Critical: Failed to load 10 consecutive videos. Returning zeros.")
        # Return dummy data to prevent crash, matching shapes expected by collate
        dummy_video = np.zeros((self.seq_len, 224, 224, 3), dtype=np.uint8)
        return {"inputs": dummy_video, "emotion_label": 0}
    def get_all_labels(self):
        """
        Efficiently extracts all labels for WeightedRandomSampler.
        """
        # 1. Get the raw column of strings (e.g., 'neutral', 'joy')
        return [UnifiedEmotionConfig.map_MAFW(x[1]) for x in self.data]
    def collate_fn(self, batch):
        # Extract inputs and labels
        inputs = [item["inputs"] for item in batch]
        labels = torch.tensor([item["emotion_label"] for item in batch], dtype=torch.long)
        
        # Process using the CLIP AutoProcessor
        # This handles resizing, normalization, and converting to tensor
        processed = self.processor(
            images=inputs,  # 'images' arg handles the list of video arrays
            return_tensors="pt", 
            padding=True 
        )
        
        # 'pixel_values' is usually (B, T, C, H, W) or (B*T, C, H, W) depending on processor config
        # CLIP processor usually outputs (B, 3, 224, 224) for single images, 
        # but since we passed a list of T frames per video, check if we need to reshape.
        # However, your MELD class assigns it directly.
        input_features = processed["pixel_values"]

        return {
            "video": input_features,
            "labels": labels
        }
if __name__ == "__main__":
    # Example directory: ./MELD_dataset/
    # Inside should be: train_sent_emo.csv, train_splits/ folder, etc.
    
    # try:
        # dataset = MELDDataset(root_dir='./MELD/MELD.Raw', split='train')
        dataset = MAFWDataset(label_file_path='./MAFW/train.txt',
                             processed_video_root='./MAFW/processed_faces_tracked',
                             sequence_length=16)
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
                audio = batch["video"].cuda()          # (B, T)
                labels = batch["labels"].cuda() 