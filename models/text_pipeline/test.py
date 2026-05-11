import os
import sys
import torch
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm

# Add parent directory to path to import dataset
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import get_dataloaders
from text_pipeline.train import TextEmotionModel

def main():
    data_dir = 'data'
    batch_size = 32
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("Loading data...")
    try:
        _, test_loader, num_classes, idx2emotion = get_dataloaders(data_dir, batch_size=batch_size)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Load Model
    model_path = 'models/saved_models/text_model.pth'
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please train first.")
        return
        
    model = TextEmotionModel(num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    print("Evaluating...")
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].cpu().numpy()
            
            outputs = model(input_ids, attention_mask)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels)
            
    acc = accuracy_score(all_labels, all_preds)
    print(f"\\nText Pipeline Test Accuracy: {acc:.4f}")
    
    target_names = [idx2emotion[i] for i in range(num_classes)]
    print("\\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=target_names))
    
    # Save results
    os.makedirs('Results/plots', exist_ok=True)
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=target_names, yticklabels=target_names)
    plt.title('Text Pipeline Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('Results/plots/text_confusion_matrix.png')
    print("Saved confusion matrix to Results/plots/text_confusion_matrix.png")
    
    # Save accuracy table
    results_df = pd.DataFrame({
        'Model': ['Text-Only'],
        'Accuracy': [acc]
    })
    
    # Append to existing or create new
    csv_path = 'Results/text_results.csv'
    results_df.to_csv(csv_path, index=False)

if __name__ == '__main__':
    main()
