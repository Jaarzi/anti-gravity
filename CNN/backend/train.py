import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from model import DeepfakeCNN
from predict import extract_mel_spectrogram

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_DIR = os.path.join(BASE_DIR, 'dataset', 'real')
FAKE_DIR = os.path.join(BASE_DIR, 'dataset', 'fake')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'deepfake_cnn.pth')

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REAL_DIR, exist_ok=True)
os.makedirs(FAKE_DIR, exist_ok=True)

class DummyAudioDataset(Dataset):
    """
    In a real project, this would scan dataset/real and dataset/fake,
    load the .wav files, and return (mel_spectrogram_tensor, label).
    For this demo, we generate random tensors matching the expected input shape
    to ensure we have a working model file.
    """
    def __init__(self, size=100):
        self.size = size
        
    def __len__(self):
        return self.size
        
    def __getitem__(self, idx):
        # 0: FAKE, 1: REAL
        label = np.random.randint(0, 2)
        # Random tensor simulating a log Mel spectrogram (1 channel, 128 mels, ~130 time steps)
        tensor = torch.randn(1, 128, 130)
        return tensor, torch.tensor(label, dtype=torch.long)

def train_model():
    print("Setting up training...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize model
    model = DeepfakeCNN().to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Dataset and DataLoader
    print("Loading dataset (using dummy data for initialization)...")
    dataset = DummyAudioDataset(size=50) # small dataset just to initialize weights
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    num_epochs = 2
    
    print("Starting training loop...")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        for i, (inputs, labels) in enumerate(dataloader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(dataloader):.4f}")
        
    # Save the model
    print(f"Saving model to {MODEL_PATH}")
    torch.save(model.state_dict(), MODEL_PATH)
    print("Training complete! Model saved successfully.")

if __name__ == '__main__':
    print("NOTE: This script generates a pre-trained dummy model file for the AI Deepfake Detector.")
    print("In a real environment, you would place your .wav files in dataset/real/ and dataset/fake/")
    print("and replace DummyAudioDataset with a real Librosa loader.")
    train_model()
