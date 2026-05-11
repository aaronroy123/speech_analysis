import os
import sys
import torch
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import torchaudio.transforms as T
from tqdm import tqdm

# Add parent directory to path to import dataset
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import get_dataloaders
from fusion_pipeline.train import FusionEmotionModel

def main():
    data_dir = 'data'
    batch_size = 32
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Transforms
    mel_transform = T.MelSpectrogram(sample_rate=16000, n_fft=1024, hop_length=512, n_mels=64)
    amplitude_to_db = T.AmplitudeToDB()
    def transform(waveform):
        return amplitude_to_db(mel_transform(waveform))

    print("Loading data...")
    try:
        _, test_loader, num_classes, idx2emotion = get_dataloaders(data_dir, batch_size=batch_size, transform=transform)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Load Model
    model_path = 'models/saved_models/fusion_model.pth'
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please train first.")
        return
        
    model = FusionEmotionModel(num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    print("Evaluating...")
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader):
            speech_inputs = batch['speech'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].cpu().numpy()
            
            outputs = model(speech_inputs, input_ids, attention_mask)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels)
            
    acc = accuracy_score(all_labels, all_preds)
    print(f"\\nFusion Pipeline Test Accuracy: {acc:.4f}")
    
    target_names = [idx2emotion[i] for i in range(num_classes)]
    print("\\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=target_names))
    
    # Save results
    os.makedirs('Results/plots', exist_ok=True)
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', xticklabels=target_names, yticklabels=target_names)
    plt.title('Fusion Pipeline Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('Results/plots/fusion_confusion_matrix.png')
    print("Saved confusion matrix to Results/plots/fusion_confusion_matrix.png")
    
    # Save accuracy table
    results_df = pd.DataFrame({
        'Model': ['Fusion'],
        'Accuracy': [acc]
    })
    
    # Append to existing
    csv_path = 'Results/fusion_results.csv'
    results_df.to_csv(csv_path, index=False)
    
    # Create final combined table
    try:
        speech_df = pd.read_csv('Results/speech_results.csv')
        text_df = pd.read_csv('Results/text_results.csv')
        final_df = pd.concat([speech_df, text_df, results_df])
        final_df.to_csv('Results/all_models_accuracy.csv', index=False)
        print("\\nCombined Accuracy Table saved to Results/all_models_accuracy.csv")
    except Exception as e:
        print("Could not combine accuracy tables. Ensure all 3 models are tested.")

if __name__ == '__main__':
    main()
