# 👁️ AI Retinal Scan Health Predictor

An AI-powered web application that analyzes retinal images to detect potential eye diseases using deep learning.

## Features
- Upload retinal scan images
- AI-powered disease detection
- Confidence score visualization
- Grad-CAM heatmap explanations
- Modern, responsive UI

## Tech Stack
- **Backend:** Python, Flask
- **AI/ML:** TensorFlow, Keras (ResNet50)
- **Image Processing:** OpenCV, NumPy
- **Frontend:** HTML5, CSS3, JavaScript
- **Visualization:** Grad-CAM

## Installation
```bash
# Clone repository
git clone <your-repo>
cd ai-retinal-predictor

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download model
python3 download_model.py

# Run application
python3 app.py
```

## Usage
1. Open http://localhost:5000
2. Upload a retinal scan image
3. Click "Analyze Retinal Scan"
4. View AI prediction and heatmap

## Model Details
- Architecture: ResNet50 (transfer learning)
- Input: 224x224 RGB images
- Output: Binary classification (Healthy/Diseased)
- Explainability: Grad-CAM heatmaps

## License
MIT License
