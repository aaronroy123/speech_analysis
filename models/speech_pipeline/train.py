import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio.transforms as T
from tqdm import tqdm
from sklearn.metrics import accuracy_score

# Add parent directory to path to import dataset
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import get_dataloaders

class SpeechEmotionModel(nn.Module):
    def __init__(self, num_classes):
        super(SpeechEmotionModel, self).__init__()
        # Input shape: (Batch, Channels=1, Mel_bins=64, Time)
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # After 3 max pools of 2x2, Mel_bins=64 becomes 8.
        # Channels=64.
        # We want to reshape for LSTM: (Batch, Time, Features)
        
        self.lstm = nn.LSTM(input_size=64 * 8, hidden_size=128, num_layers=2, batch_first=True, bidirectional=True)
        
        self.fc = nn.Sequential(
            nn.Linear(128 * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x is (Batch, 1, Mel_bins, Time)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        
        # Reshape for LSTM: (Batch, Channels, Freq, Time) -> (Batch, Time, Channels*Freq)
        batch_size, channels, freq, time = x.size()
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.view(batch_size, time, channels * freq)
        
        # LSTM
        self.lstm.flatten_parameters()
        lstm_out, _ = self.lstm(x) # lstm_out: (Batch, Time, Hidden*2)
        
        # Pool over time (mean pooling)
        x = torch.mean(lstm_out, dim=1) # (Batch, Hidden*2)
        
        # Classifier
        x = self.fc(x)
        return x

def main():
    # Config
    data_dir = '../../data' # Path to dataset relative to this script's execution dir
    if not os.path.exists(data_dir):
        # fallback to project root data dir
        data_dir = 'data'
        
    epochs = 20
    batch_size = 32
    learning_rate = 1e-3
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Transforms (MelSpectrogram)
    mel_transform = T.MelSpectrogram(
        sample_rate=16000,
        n_fft=1024,
        hop_length=512,
        n_mels=64
    )
    
    amplitude_to_db = T.AmplitudeToDB()
    
    def transform(waveform):
        mel_spec = mel_transform(waveform)
        log_mel_spec = amplitude_to_db(mel_spec)
        return log_mel_spec

    print("Loading data...")
    try:
        train_loader, test_loader, num_classes, idx2emotion = get_dataloaders(
            data_dir, batch_size=batch_size, transform=transform
        )
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Model
    model = SpeechEmotionModel(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Save dir
    os.makedirs('models/saved_models', exist_ok=True)
    best_acc = 0.0

    print("Starting training...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        preds_list = []
        labels_list = []
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in loop:
            inputs = batch['speech'].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            preds_list.extend(preds.cpu().numpy())
            labels_list.extend(labels.cpu().numpy())
            
            loop.set_postfix(loss=loss.item())
            
        train_acc = accuracy_score(labels_list, preds_list)
        
        # Evaluate
        model.eval()
        val_preds = []
        val_labels = []
        with torch.no_grad():
            for batch in test_loader:
                inputs = batch['speech'].to(device)
                labels = batch['label'].to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
                
        val_acc = accuracy_score(val_labels, val_preds)
        print(f"Epoch {epoch+1} - Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'models/saved_models/speech_model.pth')
            print("Saved best model.")

if __name__ == '__main__':
    main()
