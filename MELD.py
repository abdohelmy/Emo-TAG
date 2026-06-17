
# import pandas as pd
# from torch.utils.data import Dataset
# from decord import VideoReader, cpu
# import torch
# import os

# class MELDDataset_Video(Dataset):
#     def __init__(self, csv_path, processed_video_dir, split='train'):
#         """
#         Args:
#             csv_path: Path to MELD csv (e.g., 'train_sent_emo.csv')
#             processed_video_dir: Path to root of processed videos (e.g., 'MELD.Processed')
#             split: 'train', 'dev', or 'test' (matches MELD folder naming conventions)
#         """
#         self.data = pd.read_csv(csv_path)
#         self.root_dir = processed_video_dir
        
#         # MELD emotion mapping
#         self.emotion_map = {
#             'neutral': 0, 'surprise': 1, 'fear': 2, 'sadness': 3, 
#             'joy': 4, 'disgust': 5, 'anger': 6
#         }
        
#         # Determine subfolder name based on split
#         # MELD folder naming is sometimes inconsistent, adjust as needed
#         if split == 'train': self.subfolder = 'train_splits'
#         elif split == 'dev': self.subfolder = 'dev_splits_complete'
#         else: self.subfolder = 'output_repeated_splits_test' # Common MELD test folder name

#     def __len__(self):
#         return len(self.data)

#     def __getitem__(self, idx):
#         row = self.data.iloc[idx]
        
#         # Construct filename: diaX_uttY.mp4
#         filename = f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}.mp4"
#         video_path = os.path.join(self.root_dir, self.subfolder, filename)
        
#         # 1. Load Video (using Decord for speed)
#         # Handle case where file might be missing/corrupt
#         try:
#             vr = VideoReader(video_path, ctx=cpu(0))
#             # Sample 16 frames uniformly
#             frame_indices = torch.linspace(0, len(vr)-1, 16).long()
#             video_tensor = vr.get_batch(frame_indices).asnumpy()
            
#             # (T, H, W, C) -> (C, T, H, W) and Normalize
#             video_tensor = torch.from_numpy(video_tensor).permute(3, 0, 1, 2).float() / 255.0
            
#         except Exception as e:
#             # Return zero tensor if video is broken (prevents training crash)
#             print(f"Error loading {filename}: {e}")
#             video_tensor = torch.zeros((3, 16, 224, 224))

#         # 2. Get Label
#         label = self.emotion_map[row['Emotion']]
        
#         return video_tensor, label


import os
import torch
import pandas as pd
import numpy as np
import random
from torch.utils.data import Dataset
# from emo_utils.emo_config import UnifiedEmotionConfig
from torch.utils.data import DataLoader

# from my_affectgpt.emo_utils.emo_config import UnifiedEmotionConfig
from emo_config import UnifiedEmotionConfig
import random
import torchvision.transforms.functional as F
import torch
import librosa
from transformers import AutoProcessor
import random 
from transformers import Wav2Vec2Processor
from transformers import Wav2Vec2FeatureExtractor
try:
    from decord import VideoReader, cpu
except ImportError:
    pass # Decord not installed; handle accordingly
try:
    from audiomentations import Compose, AddGaussianNoise, Gain, AirAbsorption, OneOf
except ImportError:
    pass # Decord not installed; handle accordingly
from PIL import Image
# Define the pipeline for Raw Audio
# We use conservative settings because your clips are short.

class MELDDataset_Video(Dataset):
    def __init__(self, csv_path, video_dir, split='train', num_frames=16):
        """
        Args:
            csv_path: Path to MELD csv (e.g., 'train_sent_emo.csv').
            video_dir: Root directory containing the MELD subfolders.
            split: 'train', 'dev', or 'test'.
            num_frames: Number of frames to sample (default 16).
        """

        self.data = pd.read_csv(csv_path)
        self.root_dir = video_dir
        self.num_frames = num_frames
        self.train = (split == 'train')
        # pretrained = "/home/es.aau.dk/yi43jj/emo/emobind/emo_models/video_model/EVA02_CLIP_L_psz14_224to336.pt" # or "/path/to/EVA02_CLIP_B_psz16_s8B.pt"
        # model_name = "EVA02-CLIP-L-14-336"
        # model, _, preprocess = create_model_and_transforms(model_name, pretrained, force_custom_clip=True)
        # self.processor = preprocess
        # del model
        self.processor = AutoProcessor.from_pretrained("openai/clip-vit-large-patch14")
        # MELD emotion mapping
        # self.emotion_map = {
        #     'neutral': 0, 'surprise': 1, 'fear': 2, 'sadness': 3, 
        #     'joy': 4, 'disgust': 5, 'anger': 6
        # }
        
        # Determine specific subfolder based on split name
        if split == 'train':
            self.subfolder = 'train_splits'
        elif split == 'dev':
            self.subfolder = 'dev_splits_complete'
        else:
            self.subfolder = 'output_repeated_splits_test'

    def __len__(self):
        return len(self.data)
    
    def augment_clip_numpy(self, frames):
        """
        frames: np.ndarray (T, H, W, C), uint8
        returns: np.ndarray (T, H, W, C)
        """

        T, H, W, C = frames.shape

        # ---- sample params ONCE ----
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
            # to torch (C, H, W)
            x = torch.from_numpy(f).permute(2, 0, 1).float() / 255.0

            x = F.resized_crop(x, top, left, crop_h, crop_w, size=(H, W))
            x = F.rotate(x, angle)

            if do_flip:
                x = F.hflip(x)

            x = F.adjust_brightness(x, brightness)
            x = F.adjust_contrast(x, contrast)

            # back to numpy (H, W, C)
            x = (x.clamp(0, 1) * 255).byte()
            x = x.permute(1, 2, 0).numpy()

            out.append(x)

        return np.stack(out, axis=0)

    def __getitem__(self, idx):
        attempts = 0
        # Retry up to 10 times if a file is missing/corrupt
        while attempts < 10:
            try:
                row = self.data.iloc[idx]
                
                # Construct filename: diaX_uttY.mp4
                filename = f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}.mp4"
                # video_path = os.path.join(self.root_dir, self.subfolder, filename)
                video_path = os.path.join(self.root_dir, filename)


                # 1. Load Video using Decord (Fast & Efficient)
                # ctx=cpu(0) is crucial for DataLoader multiprocessing compatibility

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
                # breakpoint()
                video_data = vr.get_batch(indices).numpy()
                # video_data = [Image.fromarray(video_data[idx, :, :, :]).convert('RGB') for idx in range(num_frames)]
                
                # Get Label
                label = UnifiedEmotionConfig.map_meld(row['Emotion'])
                
                return {"inputs": video_data, "emotion_label": label}

            except Exception as e:
                # If loading fails (missing file/corrupt), pick a random new index and retry
                # print(f"Warning: Failed to load {filename} ({e}). Retrying...")
                print(f"Warning: Failed to load {filename} ({e}). Retrying...")
                idx = random.randint(0, len(self.data) - 1)
                attempts += 1

        # Fallback if 10 consecutive videos fail (prevents crash)
        print("Critical: Failed to load 10 consecutive videos. Returning zeros.")
        return torch.zeros((3, self.num_frames, 224, 224)), 0
    def get_all_labels(self):
        """
        Efficiently extracts all labels for WeightedRandomSampler.
        """
        # 1. Get the raw column of strings (e.g., 'neutral', 'joy')
        return [UnifiedEmotionConfig.map_meld(x) for x in self.data['Emotion']]
    def collate_fn(self, batch):
        # Extract audio tensors
        inputs = [item["inputs"] for item in batch]
        labels = torch.tensor([item["emotion_label"] for item in batch], dtype=torch.long)
        if self.train:
            videos = []
            for frames in inputs:
                frames = self.augment_clip_numpy(frames)
                videos.append(frames)
        else:
            videos = inputs
        # text = ['<|AUDIO|>' for _ in range(len(inputs))]
        processed = self.processor(
            images = videos,
            return_tensors="pt", 
            # padding=True 
        )
        # input_features = processed["input_features"]
        input_features = processed["pixel_values"]


        return {
            "video": input_features,             # (B, T)
            "labels": labels             # (B,)
    }


class MELDDataset(Dataset):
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
        'fear': 2,
        'sadness': 3,
        'joy': 4,
        'disgust': 5,
        'anger': 6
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
        self.train = (split == 'train')

        # self.processor = AutoProcessor.from_pretrained(
        #     "zhifeixie/Audio-Reasoner", 
        #     trust_remote_code=True
        # )
        # self.processor = AutoProcessor.from_pretrained("TencentGameMate/chinese-hubert-large")
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained("TencentGameMate/chinese-hubert-large")
        # model_id = "nvidia/audio-flamingo-next-think-hf"

        # self.processor = AutoProcessor.from_pretrained(model_id)
        self.transforms  = Compose([
    # 1. Add static noise (Safe)
                AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.01, p=0.5),

                # 2. Change Volume (Gain)
                # Don't go too quiet (-10) or you lose the signal.
                Gain(min_gain_db=-10, max_gain_db=5, p=0.5),
                
                # 3. Simulate Distance (Air Absorption)
                # This filters high frequencies slightly, like a mic being 2 meters away.
                AirAbsorption(min_distance=2.0, max_distance=10.0, p=0.3),
            ])
        if self.split not in ['train', 'dev', 'test']:
            raise ValueError("Split must be one of 'train', 'dev', or 'test'")

        # Define file paths based on the standard MELD structure
        self.csv_path = os.path.join(self.root_dir, f"{self.split}_sent_emo.csv")
        if self.split == 'train':
            self.video_folder = os.path.join(self.root_dir, "train_splits")
        elif self.split == 'dev':
            self.video_folder = os.path.join(self.root_dir, "dev_splits_complete")
        # self.video_folder = os.path.join(self.root_dir, f"{self.split}_splits")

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

        max_retries = 5
        attempt = 0

        while attempt < max_retries:
            row = self.data.iloc[idx]

            # 1. Parse Text Data
            text = row['Utterance']
            speaker = row['Speaker']
                
            # 2. Parse Identifiers (needed for file naming)
            dialogue_id = row['Dialogue_ID']
            utterance_id = row['Utterance_ID']
                
            # 3. Construct Video File Path
            video_filename = f"dia{dialogue_id}_utt{utterance_id}.mp4"
            video_path = os.path.join(self.video_folder, video_filename)

            # 4. Parse Labels
            emotion_raw = row['Emotion'].lower() if isinstance(row['Emotion'], str) else row['Emotion']
            sentiment_raw = row['Sentiment'].lower() if isinstance(row['Sentiment'], str) else row['Sentiment']

            emotion_label = emotion_raw
            sentiment_label = self.SENTIMENT_MAP.get(sentiment_raw, -1)

            try:
                audio, sr = librosa.load(
                    video_path,
                    sr=16000,
                    mono=True
                )

                sample = {
                    'text': text,
                    'speaker': speaker,
                    'emotion_label': emotion_label,
                    'sentiment_label': torch.tensor(sentiment_label, dtype=torch.long),
                    'audio': audio,
                    'dialogue_id': str(dialogue_id)+'_'+str(utterance_id),
                    'text': text,
                    'path': video_path,
                }

                return sample  

            except Exception as e:
                print(f"Error loading video file {video_path}: {e}")

                # load another random row
                idx = random.randint(0, len(self.data) - 1)
                attempt += 1

        # hard failure if everything fails
        raise RuntimeError("Failed to load a valid video file after multiple attempts")


    def get_all_labels(self):
        """
        Efficiently extracts all labels for WeightedRandomSampler.
        """
        # 1. Get the raw column of strings (e.g., 'neutral', 'joy')
        return [UnifiedEmotionConfig.map_meld(x) for x in self.data['Emotion']]
    def collate_fn(self, batch):
        # Extract audio tensors
        audios = [item["audio"] for item in batch]
        labels = [item["emotion_label"] for item in batch]
        dialogue_ids = [item["dialogue_id"] for item in batch]
        utterances = [item["text"] for item in batch]
        text = ['<|AUDIO|>' for _ in range(len(audios))]
        path = [item["path"] for item in batch]
        # if self.train:
        #     audio_array = []

        #     for clip in audios:
        #         # 1. Augment the individual clip
        #         # Note: explicit sample_rate is required for some transforms like TimeStretch
        #         aug_clip = self.transforms(samples=clip, sample_rate=16000)
                
        #         audio_array.append(aug_clip)
   
        # else:
        audio_array = audios
        # processed = self.processor(
        #     # text = text,
        #     raw_speech=audio_array, 
        #     sampling_rate=16000,
        #     max_length=160000,
        #     truncation=True,
        #     return_tensors="pt", 
        #     padding=True 
        # )


        # input_features = processed["input_features"]
        # input_features = processed


        return {

            "audio": audio_array,             # (B, T)
            "labels": labels,
            "dialogue_ids": dialogue_ids,
            "utterances": utterances,
            "path": path
    }
# --- Usage Example ---
if __name__ == "__main__":
    # Example directory: ./MELD_dataset/
    # Inside should be: train_sent_emo.csv, train_splits/ folder, etc.

    # try:
        dataset = MELDDataset(root_dir='./MELD/MELD.Raw', split='train')
        # dataset = MELDDataset_Video(
        #     csv_path='./MELD/MELD.Raw/train_sent_emo.csv',
        #     video_dir='./MELD.Processed_Clean',
        #     split='train',
        #     num_frames=16
        # )
        print(f"Dataset size: {len(dataset)}")

        # Fetch one sample
        # sample = dataset[0]
        loader = DataLoader(
            dataset,
            batch_size=1,
            # sampler=sampler,
            collate_fn=dataset.collate_fn,
            num_workers=0
                    )

        import torch
        from transformers import AutoModel, AutoProcessor

        model_id = "nvidia/audio-flamingo-next-think-hf"

        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        ).eval()
        model_id = "nvidia/audio-flamingo-next-think-hf"
        # model_id = "nvidia/audio-flamingo-next-captioner-hf"    
        processor = AutoProcessor.from_pretrained(model_id)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = "Qwen/Qwen2.5-14B-Instruct"

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model_llm = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,

            device_map="cuda"
        ).eval()
        for epoch in range(5):
            for batchs in loader:
                        audio = batchs["audio"]         # (B, T)
                        labels = batchs["labels"]
                        dialogue_ids = batchs["dialogue_ids"][0]
                        utterances = batchs["utterances"][0]
                        label = labels[0]
                        path = batchs["path"][0]

                        prompt =    (
                                # f"Reason step by step with timestamps before answering. Accurately describe the vocal tone of the first speaker, mention the mood, delivery,  pitch variation, speed, and intensity over the timestamps. "
                               "Reason step by step with timestamps before answering. Describe only the first speaker's vocal tone and delivery. Do not infer the emotion label. Mention pitch, loudness, speaking rate, pauses, tension, laughter, sighing, or uncertainty if audible. Final answer after thinking must be one  phrase in the format [tone]: description." )
                        conversation = [
                            [
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": prompt,
                                        },
                                        {"type": "audio", "path": path},
                                    ],
                                }
                            ]
                        ]

                        batch = processor.apply_chat_template(
                            conversation,
                            # audio=audio[0],
                            tokenize=True,
                            add_generation_prompt=True,
                            return_dict=True,
                        ).to(model.device)

                        if "input_features" in batch:
                            batch["input_features"] = batch["input_features"].to(model.dtype)

                        generated = model.generate(
                            **batch,
                            max_new_tokens=4096,
                            repetition_penalty=1.2,
                        )

                        prompt_len = batch["input_ids"].shape[1]
                        completion = generated[:, prompt_len:]
                        text = processor.batch_decode(
                            completion,
                            skip_special_tokens=True,
                            clean_up_tokenization_spaces=False,
                        )[0]
                        print(f"Dialogue ID: {dialogue_ids}, Utterance: {utterances}, Label: {label}")
                        print(text)


                        prompt = f"""
                        You are a tone extractor.
                        Extract the vocal tone description from the text.
                        If there are two speakers focus on speaker_1.
                        Stay true to the text and do not infer any information that is not explicitly mentioned. Be concise but descriptive. put the final output in the format [tone]: description.

                        Input:
                        {text}

                        Output:
                        """

                        inputs = tokenizer(prompt, return_tensors="pt").to(model_llm.device)

                        output = model_llm.generate(
                            **inputs,
                            max_new_tokens=50,
                            do_sample=False
                        )

                        print(tokenizer.decode(output[0], skip_special_tokens=True))
                        breakpoint()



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

