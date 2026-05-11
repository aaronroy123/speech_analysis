@echo off
echo Starting Multimodal Emotion Recognition Pipeline...
echo ====================================================

echo [1/6] Training Speech Model...
py -3.12 models\speech_pipeline\train.py

echo [2/6] Testing Speech Model...
py -3.12 models\speech_pipeline\test.py

echo [3/6] Training Text Model...
py -3.12 models\text_pipeline\train.py

echo [4/6] Testing Text Model...
py -3.12 models\text_pipeline\test.py

echo [5/6] Training Fusion Model...
py -3.12 models\fusion_pipeline\train.py

echo [6/6] Testing Fusion Model...
py -3.12 models\fusion_pipeline\test.py

echo ====================================================
echo All pipelines completed! Check the Results\plots folder for visualizations.
pause
