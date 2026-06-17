'''
Modality (01 = full-AV, 02 = video-only, 03 = audio-only).
Vocal channel (01 = speech, 02 = song).
Emotion (01 = neutral, 02 = calm, 03 = happy, 04 = sad, 05 = angry, 06 = fearful, 07 = disgust, 08 = surprised).
Emotional intensity (01 = normal, 02 = strong). NOTE: There is no strong intensity for the 'neutral' emotion.
Statement (01 = "Kids are talking by the door", 02 = "Dogs are sitting by the door").
Repetition (01 = 1st repetition, 02 = 2nd repetition).
Actor (01 to 24. Odd numbered actors are male, even numbered actors are female).
'''


import os
import torch
from torch.utils.data import Dataset
from emo_utils.emo_config import UnifiedEmotionConfig
class RAVDESSDataset(Dataset):
    """
    PyTorch Dataset for RAVDESS (Speech Only).
    
    Structure:
    - Expects a root directory containing folders 'Actor_01', 'Actor_02', etc.
    - Parses filenames to extract labels based on the official convention:
      Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor
    """

    # Official RAVDESS Emotion Labels
    # Note: 'calm' (02) is often merged with 'neutral' (01) in some benchmarks, 
    # but we keep them distinct here to respect the raw dataset.
    EMOTION_MAP = {
        '01': 0, # Neutral
        '02': 1, # Calmemo_utils.
        '03': 2, # Happy
        '04': 3, # Sad
        '05': 4, # Angry
        '06': 5, # Fearful
        '07': 6, # Disgust
        '08': 7  # Surprised
    }
    
    # Reverse map for debugging
    ID_TO_EMOTION = {v: k for k, v in EMOTION_MAP.items()}

    def __init__(self, root_dir):
        """
        Args:
            root_dir (str): Path to the folder containing 'Actor_01', 'Actor_02', ...
        """
        self.root_dir = root_dir
        self.data = []
        
        self._parse_dataset()

    def _parse_dataset(self):
        print(f"Scanning RAVDESS speech data in: {self.root_dir}...")
        
        if not os.path.exists(self.root_dir):
            raise FileNotFoundError(f"Directory not found: {self.root_dir}")

        # RAVDESS organizes files by Actor folders (Actor_01 to Actor_24)
        for actor_dir in os.listdir(self.root_dir):
            if not actor_dir.startswith('Actor_'):
                continue
                
            actor_path = os.path.join(self.root_dir, actor_dir)
            
            for filename in os.listdir(actor_path):
                if not filename.endswith('.wav'):
                    continue

                # Filename format: 03-01-06-01-02-01-12.wav
                parts = filename.split('.')[0].split('-')
                
                # Safety check for filename format
                if len(parts) != 7:
                    continue
                
                # Parsing identifiers
                modality = parts[0]
                vocal_channel = parts[1] # 01=Speech, 02=Song
                emotion = parts[2]       # 01-08
                intensity = parts[3]     # 01=Normal, 02=Strong
                statement = parts[4]
                repetition = parts[5]
                actor_id = parts[6]
                
                # --- FILTER: SPEECH ONLY ---
                # We strictly want Vocal Channel 01 (Speech). 
                # (02 is Song)
                if vocal_channel != '01':
                    continue
                
                # Construct sample
                self.data.append({
                    'path': os.path.join(actor_path, filename),
                    'emotion_raw': emotion,
                    'emotion_label': UnifiedEmotionConfig.map_ravdess(emotion),
                    'intensity': int(intensity),
                    'actor_id': int(actor_id),
                    'gender': 'female' if int(actor_id) % 2 == 0 else 'male'
                })

        print(f"Loaded {len(self.data)} speech samples.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        sample = self.data[idx]

        # Return dict
        result = {
            'path': sample['path'],
            'emotion_label': torch.tensor(sample['emotion_label'], dtype=torch.long),
            'intensity': torch.tensor(sample['intensity'], dtype=torch.long),
            'actor_id': sample['actor_id'],
            'gender': sample['gender']
        }

        # --- OPTIONAL: Load Audio ---
        # If you have torchaudio installed, uncomment the lines below:
        
        # import torchaudio
        # waveform, sample_rate = torchaudio.load(sample['path'])
        # result['audio'] = waveform
        # result['sample_rate'] = sample_rate

        return result

    def get_all_labels(self):
            """
            Returns list of integer labels for every sample in the dataset.
            """
            # self.data is a list of dicts: {'emotion_label': 4, ...}
            # We access the int directly, not the tensor.
            return [sample['emotion_label'] for sample in self.data]

# --- Usage Example ---
if __name__ == "__main__":
    # Example directory structure:
    # ./RAVDESS/
    #    ├── Actor_01/
    #    │      └── 03-01-01-01-01-01-01.wav
    #    ├── Actor_02/
    #    ...
    
    root = './RAVDESS' 
    
    try:
        dataset = RAVDESSDataset(root_dir=root)
        
        if len(dataset) > 0:
            sample = dataset[0]
            print("\n--- Sample 0 ---")
            print(f"Path: {sample['path']}")
            print(f"Emotion Label: {sample['emotion_label']} (Raw: {dataset.ID_TO_EMOTION[sample['emotion_label'].item()]})")
            print(f"Intensity: {'Strong' if sample['intensity'] == 2 else 'Normal'}")
            print(f"Gender: {sample['gender']}")
        else:
            print("No speech files found. Check if your dataset contains '01' in the second slot of the filename.")
            
    except Exception as e:
        print(f"Error: {e}")