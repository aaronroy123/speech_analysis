# Multimodal Emotion Recognition

This project implements a Multimodal Emotion Recognition system using the Toronto Emotional Speech Set (TESS). It includes three distinct pipelines to classify emotions:
1. **Speech Pipeline:** Uses audio features (Mel-spectrograms).
2. **Text Pipeline:** Uses text features (transcripts from audio).
3. **Fusion Pipeline:** Combines both speech and text representations.

## Setup Instructions

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download the Dataset:**
   We use the TESS dataset from Kaggle.
   Ensure you have your `kaggle.json` credentials configured.
   ```bash
   kaggle datasets download -d ejlok1/toronto-emotional-speech-set-tess
   unzip toronto-emotional-speech-set-tess.zip -d data/
   ```
   *Note: Place the extracted folders (`OAF_...` and `YAF_...`) directly inside the `data/` directory at the project root.*

## Running the Models

### Speech Pipeline
```bash
python models/speech_pipeline/train.py
python models/speech_pipeline/test.py
```

### Text Pipeline
```bash
python models/text_pipeline/train.py
python models/text_pipeline/test.py
```

### Fusion Pipeline
```bash
python models/fusion_pipeline/train.py
python models/fusion_pipeline/test.py
```

## Results
Results including accuracy tables, confusion matrices, and t-SNE plots are stored in the `Results/` directory.

## Report
The final analysis and architecture decisions are documented in `report.md`.
