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
from speech_pipeline.train import SpeechEmotionModel
from text_pipeline.train import TextEmotionModel

class FusionEmotionModel(nn.Module):
    def __init__(self, num_classes):
        super(FusionEmotionModel, self).__init__()
        # Instantiate speech and text models
        self.speech_model = SpeechEmotionModel(num_classes)
        self.text_model = TextEmotionModel(num_classes, freeze_bert=True)
        
        # Remove their classification heads and keep the embeddings
        # The speech model output before fc is (Batch, 128*2=256)
        # The text model output before fc is (Batch, 768)
        
        # Override the fc layers to be identity
        self.speech_model.fc = nn.Identity()
        self.text_model.fc = nn.Identity()
        
        # Fusion Classifier (256 + 768 = 1024)
        self.fusion_fc = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, speech_inputs, input_ids, attention_mask):
        speech_features = self.speech_model(speech_inputs)
        text_features = self.text_model(input_ids, attention_mask)
        
        # Late Fusion: Concatenation
        fused_features = torch.cat((speech_features, text_features), dim=1)
        
        # Classifier
        x = self.fusion_fc(fused_features)
        return x

def main():
    # Config
    data_dir = '../../data' # Path to dataset relative to this script's execution dir
    if not os.path.exists(data_dir):
        data_dir = 'data'
        
    epochs = 2
    batch_size = 32
    learning_rate = 5e-4
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Transforms (MelSpectrogram)
    mel_transform = T.MelSpectrogram(sample_rate=16000, n_fft=1024, hop_length=512, n_mels=64)
    amplitude_to_db = T.AmplitudeToDB()
    def transform(waveform):
        return amplitude_to_db(mel_transform(waveform))

    print("Loading data...")
    try:
        train_loader, test_loader, num_classes, idx2emotion = get_dataloaders(
            data_dir, batch_size=batch_size, transform=transform
        )
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Model
    model = FusionEmotionModel(num_classes=num_classes).to(device)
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
            speech_inputs = batch['speech'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            outputs = model(speech_inputs, input_ids, attention_mask)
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
                speech_inputs = batch['speech'].to(device)
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['label'].to(device)
                
                outputs = model(speech_inputs, input_ids, attention_mask)
                _, preds = torch.max(outputs, 1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
                
        val_acc = accuracy_score(val_labels, val_preds)
        print(f"Epoch {epoch+1} - Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'models/saved_models/fusion_model.pth')
            print("Saved best model.")

if __name__ == '__main__':
    main()
