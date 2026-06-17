import os
import re
import torch
from torch.utils.data import Dataset
from my_affectgpt.emo_utils.emo_config import UnifiedEmotionConfig
from torch.utils.data import DataLoader
import torchaudio
from transformers import AutoProcessor
from transformers import (
    Wav2Vec2FeatureExtractor,
    HubertModel,
)
class IEMOCAPDataset(Dataset):
    """
    PyTorch Dataset for IEMOCAP (Interactive Emotional Dyadic Motion Capture Database).
    
    This class parses the raw text label files in 'EmoEvaluation' and maps them 
    to the segmented audio files in 'sentences/wav'.
    """
    EMOTION_MAP = {
        'neutral': 0,
        'surprise': 1,
        'fear': 2,
        'sadness': 3,
        'joy': 4,
        'disgust': 5,
        'anger': 6
    }
    # Standard IEMOCAP Labels
    # 'exc' (Excitement) is often merged with 'hap' (Happiness) in research papers.
    # Here we keep them separate, but you can merge them if needed.
    EMOTION_MAP = {
        'neu': 0,  # Neutral
        'frust': 1, # Frustration (sometimes labeled 'fru')
        'fru': 1,
        'sad': 2,  # Sadness
        'hap': 3,  # Happiness
        'exc': 4,  # Excitement
        'ang': 5,  # Anger
        'sur': 6,  # Surprise
        'fea': 7,  # Fear
        'dis': 8,  # Disgust
        # 'oth': -1,  # Other
        # 'xxx': -1  # Undecided (usually filtered out)
    }

    def __init__(self, root_dir, sessions=(1, 2, 3, 4, 5), only_audio=True):
        """
        Args:
            root_dir (str): Path to the unzipped 'IEMOCAP_full_release' folder.
            sessions (tuple): Tuple of integers indicating which sessions to load (1-5).
                              Useful for Leave-One-Session-Out cross-validation.
            only_audio (bool): If True, only verifies audio file existence. 
        """
        self.root_dir = root_dir
        self.sessions = sessions
        self.data = []
        # self.processor = AutoProcessor.from_pretrained(
        #     "zhifeixie/Audio-Reasoner", 
        #     trust_remote_code=True
        # )
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained("TencentGameMate/chinese-hubert-large")

        # self.processor = AutoProcessor.from_pretrained("TencentGameMate/chinese-hubert-large")
        # Compile regex for parsing EmoEvaluation lines
        # Format example: [6.2901 - 8.2357]	Ses01F_impro01_F000	neu	[2.5000, 2.5000, 2.5000]
        self.line_regex = re.compile(r'\[.*\]\t(Ses\w+)\t(\w+)\t\[.*\]')

        self._parse_dataset()
        # breakpoint()

    def _parse_dataset(self):
        print(f"Parsing IEMOCAP data from: {self.root_dir} for sessions {self.sessions}...")
        
        for session_id in self.sessions:
            session_name = f"Session{session_id}"
            session_dir = os.path.join(self.root_dir, session_name)
            
            # Paths to critical subdirectories
            emo_eval_dir = os.path.join(session_dir, 'dialog', 'EmoEvaluation')
            wav_root_dir = os.path.join(session_dir, 'sentences', 'wav')
            trans_root_dir = os.path.join(session_dir, 'dialog', 'transcriptions')

            if not os.path.exists(emo_eval_dir):
                print(f"Warning: {emo_eval_dir} not found. Skipping session.")
                continue

            # Iterate over all EmoEvaluation files
            for filename in os.listdir(emo_eval_dir):
                if filename.endswith('.txt') and not filename.startswith('.'):
                    self._parse_eval_file(
                        os.path.join(emo_eval_dir, filename), 
                        wav_root_dir, 
                        trans_root_dir
                    )

        print(f"Loaded {len(self.data)} samples.")

    def _parse_eval_file(self, file_path, wav_root, trans_root):
        # The EmoEvaluation file corresponds to a specific dialog conversation
        # Filename example: Ses01F_impro01.txt
        dialog_id = os.path.splitext(os.path.basename(file_path))[0]
        
        # Construct path to the folder containing segmented wavs for this dialog
        # Structure: SessionX/sentences/wav/Ses01F_impro01/
        wav_folder = os.path.join(wav_root, dialog_id)

        # Optional: Load transcript if needed (structure is similar)
        # Structure: SessionX/dialog/transcriptions/Ses01F_impro01.txt
        # (Parsing transcript is complex due to varying formats, omitting for brevity 
        # unless requested, but this is where you'd link it).

        with open(file_path, 'r') as f:
            for line in f:
                # Skip header/empty lines
                if not line.strip() or line.startswith('%'):
                    continue
                
                match = self.line_regex.search(line)
                if match:
                    utterance_id = match.group(1) # e.g. Ses01F_impro01_F000
                    emotion_raw = match.group(2)  # e.g. neu, ang
                    
                    # Filter out 'xxx' (undecided) if desired, but we keep them for now
                    if emotion_raw not in self.EMOTION_MAP:
                        continue

                    # Construct precise wav path
                    # File: .../sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav
                    wav_path = os.path.join(wav_folder, f"{utterance_id}.wav")
                    
                    if os.path.exists(wav_path):
                        self.data.append({
                            'utterance_id': utterance_id,
                            'wav_path': wav_path,
                            'emotion_raw': emotion_raw,
                            'emotion_label': UnifiedEmotionConfig.map_iemocap(emotion_raw),
                            'session': dialog_id[:5], # e.g. Ses01
                            'speaker': utterance_id.split('_')[-1][0] # 'F' or 'M'
                        })

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        sample = self.data[idx]
        sample['emotion_raw'] = UnifiedEmotionConfig.map_iemocap(sample['emotion_raw'])

        # Return dict
        return {
            'utterance_id': sample['utterance_id'],
            'wav_path': sample['wav_path'],
            'emotion_label': torch.tensor(sample['emotion_label'], dtype=torch.long),
            'speaker': sample['speaker'],
            # 'session': sample['session']
            'audio': torchaudio.load(sample['wav_path'])[0][0].numpy() # for some reason tensor does not work
        }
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
    def get_all_labels(self):
        """
        Returns list of integer labels for every sample in the dataset.
        """
        # self.data is a list of dicts: {'emotion_label': 4, ...}
        # We access the int directly, not the tensor.
        return [sample['emotion_label'] for sample in self.data]

# --- Usage Example ---
if __name__ == "__main__":
    # Example root directory
    # Ensure this points to the folder containing Session1, Session2, etc.
    root = './IEMOCAP/IEMOCAP_full_release'
    
    try:
        # Load Sessions 1-4 as training
        dataset_train = IEMOCAPDataset(root_dir=root, sessions=(1, 2, 3, 4))
        
        # Load Session 5 as test (Standard protocol)
        dataset_test = IEMOCAPDataset(root_dir=root, sessions=(5,))
        loader = DataLoader(
            dataset_train,
            batch_size=8,
            # sampler=sampler,
            collate_fn=dataset_train.collate_fn,
            num_workers=1
                    )
        for epoch in range(5):
            for batch in loader:
                audio = batch["audio"].cuda()          # (B, T)
                labels = batch["labels"].cuda() 


        if len(dataset_train) > 0:
            sample = dataset_train[0]
            print("\n--- Sample 0 (Train) ---")
            print(f"ID: {sample['utterance_id']}")
            print(f"Path: {sample['wav_path']}")
            print(f"Emotion: {sample['emotion_label']} (Raw map in class)")
            print(f"Speaker: {sample['speaker']}")
        else:
            print("No data found. Check your root_dir path.")

    except Exception as e:
        print(f"Error: {e}")