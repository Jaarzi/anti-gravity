import torch
import torch.nn as nn
import torch.nn.functional as F

class DeepfakeCNN(nn.Module):
    def __init__(self):
        super(DeepfakeCNN, self).__init__()
        # Input shape: (Batch Size, Channels (1), Mel-Bands (128), Time Steps (approx 130 for 3 seconds))
        # Convolutional layers
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.3)
        
        # Adaptive pooling to handle variable audio lengths by fixing output size to 4x4
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        
        # Fully connected layers
        # The adaptive pool makes the flattened size 64 channels * 4 * 4 = 1024
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 2) # Output: 2 classes (0: FAKE, 1: REAL)
        
    def forward(self, x):
        # Apply conv layers with ReLU and pooling
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        
        # Ensure fixed size before FC layers
        x = self.adaptive_pool(x)
        
        # Flatten the tensor
        x = x.view(-1, 64 * 4 * 4)
        
        # Apply fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x
