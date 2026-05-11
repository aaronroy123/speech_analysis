import os
import glob
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizer
import pandas as pd
import numpy as np

class TESSDataset(Dataset):
    def __init__(self, data_dir, mode='train', test_size=0.2, random_state=42, max_length=10, transform=None):
        """
        Args:
            data_dir (str): Path to the TESS dataset root directory (containing OAF_... and YAF_... folders).
            mode (str): 'train' or 'test'.
            test_size (float): Proportion of data to use for testing.
            random_state (int): Random seed for splitting.
            max_length (int): Max token length for text.
            transform (callable, optional): Optional transform to be applied on a speech sample.
        """
        self.data_dir = data_dir
        self.mode = mode
        self.transform = transform
        self.max_length = max_length
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.resampler = torchaudio.transforms.Resample(orig_freq=24414, new_freq=16000)
        
        # Load all file paths
        self.file_paths = glob.glob(os.path.join(data_dir, '**', '*.wav'), recursive=True)
        if len(self.file_paths) == 0:
            raise ValueError(f"No .wav files found in {data_dir}. Please check the path and download the dataset.")
            
        # Parse labels and text from filenames
        # Example filename: OAF_back_angry.wav -> actress=OAF, word=back, emotion=angry
        data = []
        emotions_set = set()
        
        for path in self.file_paths:
            filename = os.path.basename(path)
            parts = filename.replace('.wav', '').split('_')
            if len(parts) >= 3:
                # Some filenames might have different formats, but generally it's Actress_Word_Emotion
                actress = parts[0]
                word = parts[1]
                emotion = parts[2].lower()
                
                # Normalize emotion labels (TESS has 7 emotions)
                # Some folders might have 'ps' for pleasant surprise
                if emotion == 'ps':
                    emotion = 'pleasant_surprise'
                elif emotion == 'sad':
                    emotion = 'sadness'
                elif emotion == 'fear':
                    emotion = 'fear' # Actually it's just 'fear' but let's keep it standard
                
                text = f"say the word {word}"
                data.append({
                    'path': path,
                    'text': text,
                    'emotion': emotion
                })
                emotions_set.add(emotion)
        
        self.df = pd.DataFrame(data)
        
        # Create label encoding
        self.emotions = sorted(list(emotions_set))
        self.emotion2idx = {emo: idx for idx, emo in enumerate(self.emotions)}
        self.idx2emotion = {idx: emo for idx, emo in enumerate(self.emotions)}
        self.num_classes = len(self.emotions)
        
        self.df['label'] = self.df['emotion'].map(self.emotion2idx)
        
        # Split data
        train_df, test_df = train_test_split(self.df, test_size=test_size, random_state=random_state, stratify=self.df['label'])
        
        if self.mode == 'train':
            self.data = train_df.reset_index(drop=True)
        else:
            self.data = test_df.reset_index(drop=True)
            
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # 1. Load and process Speech
        import soundfile as sf
        audio_data, sample_rate = sf.read(row['path'])
        waveform = torch.tensor(audio_data, dtype=torch.float32).unsqueeze(0)
        
        # Resample to 16kHz if necessary
        target_sr = 16000
        if sample_rate != target_sr:
            if sample_rate == 24414:
                waveform = self.resampler(waveform)
            else:
                resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=target_sr)
                waveform = resampler(waveform)
            sample_rate = target_sr
            
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # Pad or truncate to fixed length (3 seconds @ 16kHz = 48000 samples)
        max_samples = 48000
        if waveform.shape[1] > max_samples:
            waveform = waveform[:, :max_samples]
        elif waveform.shape[1] < max_samples:
            waveform = torch.nn.functional.pad(waveform, (0, max_samples - waveform.shape[1]))
            
        if self.transform:
            speech_features = self.transform(waveform)
        else:
            # Default fallback: return waveform directly, though usually we apply MelSpectrogram
            speech_features = waveform
            
        # 2. Load and process Text
        text = row['text']
        encoded_text = self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        input_ids = encoded_text['input_ids'].squeeze(0)
        attention_mask = encoded_text['attention_mask'].squeeze(0)
        
        # 3. Label
        label = torch.tensor(row['label'], dtype=torch.long)
        
        return {
            'speech': speech_features,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'label': label,
            'text': text,
            'emotion': row['emotion']
        }

def get_dataloaders(data_dir, batch_size=32, transform=None):
    train_dataset = TESSDataset(data_dir, mode='train', transform=transform)
    test_dataset = TESSDataset(data_dir, mode='test', transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, test_loader, train_dataset.num_classes, train_dataset.idx2emotion
