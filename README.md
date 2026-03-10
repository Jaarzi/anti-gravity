# AI Powered Deepfake Voice Detection

A complete end-to-end full-stack application that detects whether an audio clip is **REAL** or **FAKE** using a Convolutional Neural Network (CNN).

## Project Features

- **Live Voice Recording**: Record your voice directly from the browser using the microphone.
- **Audio File Upload**: Upload `.wav` or `.mp3` files for deepfake analysis.
- **Prediction Backend**: Flask API handling processing logic and ML inference.
- **Machine Learning**: Custom PyTorch CNN model predicting REAL or FAKE with confidence scores.
- **Mel Spectrograms**: Audio processing pipeline using Librosa.
- **Modern UI**: Dark glassmorphism React interface built with Tailwind CSS.

---

## Directory Structure
```
deepfake-voice-detection/
├── backend/
│   ├── app.py              # Flask server and API endpoints
│   ├── model.py            # PyTorch CNN architecture
│   ├── predict.py          # Librosa audio processing pipeline
│   ├── train.py            # Script to generate/train the model
│   ├── requirements.txt    # Python dependencies
│   └── templates/          # HTML templates for Flask
│       └── index.html      # UI built with Tailwind CSS via CDN
├── models/
│   └── deepfake_cnn.pth    # PyTorch model weights
└── dataset/
    ├── real/               # Put real audio samples here
    └── fake/               # Put fake audio samples here
```

---

## Setup Instructions

### 1. Backend Setup (Flask + PyTorch)
Ensure you have Python 3.8+ installed.

1. Open a terminal and navigate to the project root:
   ```bash
   cd C:\Users\library\Desktop\CNN
   ```
2. Install Python dependencies:
   ```bash
   pip install -r backend/requirements.txt
   ```
3. Generate the pre-trained dummy ML Model (if not already generated):
   ```bash
   python backend/train.py
   ```
   *Note: This generates a temporary model file. To train it properly, place `.wav` files in `dataset/real` and `dataset/fake` and update `train.py`.*

4. Run the Flask API Server:
   ```bash
   python backend/app.py
   ```
   The backend will start on **http://localhost:5000**.

### 2. Access the Application

Once the Flask server is running, open your web browser and navigate to:
**http://localhost:5000**

You can now record audio or upload files and test the network directly from the browser! No React or Node.js installation required.
