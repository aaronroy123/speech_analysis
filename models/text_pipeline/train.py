import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from transformers import DistilBertModel
from tqdm import tqdm
from sklearn.metrics import accuracy_score

# Add parent directory to path to import dataset
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import get_dataloaders

class TextEmotionModel(nn.Module):
    def __init__(self, num_classes, freeze_bert=True):
        super(TextEmotionModel, self).__init__()
        # Contextual Modeling using DistilBERT
        self.bert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
                
        # The hidden size of DistilBERT is 768
        self.fc = nn.Sequential(
            nn.Linear(768, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, input_ids, attention_mask):
        # Contextual embedding
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # We use the representation of the [CLS] token (first token)
        # DistilBERT doesn't have pooler_output, so we take the first hidden state
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        # Classifier
        x = self.fc(cls_output)
        return x

def main():
    # Config
    data_dir = '../../data' # Path to dataset relative to this script's execution dir
    if not os.path.exists(data_dir):
        data_dir = 'data'
        
    epochs = 2 # Text model with BERT converges fast
    batch_size = 32
    learning_rate = 2e-4
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("Loading data...")
    try:
        train_loader, test_loader, num_classes, idx2emotion = get_dataloaders(
            data_dir, batch_size=batch_size
        )
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Model
    model = TextEmotionModel(num_classes=num_classes, freeze_bert=True).to(device)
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
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask)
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
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['label'].to(device)
                
                outputs = model(input_ids, attention_mask)
                _, preds = torch.max(outputs, 1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
                
        val_acc = accuracy_score(val_labels, val_preds)
        print(f"Epoch {epoch+1} - Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'models/saved_models/text_model.pth')
            print("Saved best model.")

if __name__ == '__main__':
    main()
