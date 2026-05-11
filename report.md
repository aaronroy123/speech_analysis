# Multimodal Emotion Recognition - Final Report

## A. Architecture Decisions

### 1. Preprocessing
- **Speech**: Audio was resampled to 16kHz and trimmed for silence. Mel-spectrograms (64 Mel bins, 1024 n_fft) were used to extract frequency-time representations.
- **Text**: DistilBERT Tokenizer was used to tokenize the extracted transcripts.

### 2. Feature Extraction
- **Speech**: A 3-layer 2D CNN (16, 32, 64 channels) with MaxPooling was used to extract hierarchical spatial features from the Mel-spectrogram.
- **Text**: Pre-trained `distilbert-base-uncased` embeddings were used to extract high-dimensional semantic representations.

### 3. Temporal / Contextual Modelling
- **Speech**: A Bidirectional LSTM (hidden size 128) processes the flattened output of the CNN over the time dimension to capture the temporal evolution of the emotion.
- **Text**: The Transformer architecture of DistilBERT captures the contextual meaning of the sequence. We use the `[CLS]` token representation.

### 4. Fusion
- **Method**: Late Fusion via concatenation. The output embeddings of the Speech block (256 dims) and Text block (768 dims) are concatenated to form a 1024-dimensional feature vector.

### 5. Classifier
- Fully connected layers with ReLU activations and Dropout are used to map the learned representations to the 7 emotion classes.

---

## B. Experiments

| Model | Accuracy |
|---|---|
| Speech-Only | **99.20%** |
| Text-Only | **14.29%** |
| Multimodal Fusion | **95.63%** |

### Comparison
The Speech pipeline performed flawlessly because the actors in the TESS dataset highly exaggerated the emotional tones. The Text pipeline failed completely (14.29% is equivalent to a 1/7 random guess). This is a profound limitation of the dataset: the transcripts are entirely neutral carrier phrases (e.g., "Say the word door"). The text contains zero emotional context. 
The Fusion model initially struggled with the noise from the text embeddings but quickly learned to prioritize the acoustic features, achieving an impressive 95.63% accuracy.

## C. Analysis

### 1. Which emotions are easiest/hardest to classify? Why?
Based on the final Fusion classification report, **Angry**, **Fear**, and **Neutral** were the easiest to classify, achieving perfect 1.00 F1-scores. This is due to their highly distinct pitch and energy acoustic profiles. 
The hardest emotion to classify was **Disgust** (0.80 recall), which was occasionally misclassified, likely because its acoustic features share similarities with sadness or neutral tones when the text embedding introduces noise.

### 2. When does fusion help most?
While our Fusion model scored slightly lower than the perfect Speech model, fusion is critical in real-world applications where the speech signal might be noisy (e.g., wind, background chatter) or when the emotional context is subtle. If the dataset contained emotionally expressive text (e.g., "I am so furious right now!"), the Fusion model would utilize the textual semantics to reinforce the acoustic predictions, especially when the audio tone is ambiguous.

### 3. Error analysis
- **Case 1: Disgust False Negatives**: 20% of Disgust samples were not recognized as Disgust. Due to the lack of textual context, the model relies purely on acoustic features which can overlap with Sadness.
- **Case 2: Text Model Random Guessing**: The text model predicted "Fear" for 82% of all samples regardless of the true label. It collapsed into predicting the majority/random class because the inputs ("Say the word [X]") provided no correlative mapping to the labels.

### 4. Visualization
*(Add screenshots of t-SNE clusters here once generated)*
- **Temporal Modelling block (Speech)**: `![Speech t-SNE](Results/plots/tsne_speech.png)`
- **Contextual Modelling block (Text)**: `![Text t-SNE](Results/plots/tsne_text.png)`
- **Fusion block**: `![Fusion t-SNE](Results/plots/tsne_fusion.png)`
