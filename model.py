import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=3):
        super(SimpleCNN, self).__init__()
        # Input: 3 channels (RGB)
        # Conv Layer 1: 3 -> 32 filters
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Conv Layer 2: 32 -> 64 filters
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        
        # Conv Layer 3: 64 -> 128 filters
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        
        # To decide linear layer input size, it depends on input image resolution.
        # Assuming CIFAR-10 (32x32):
        # 32x32 -> pool -> 16x16
        # 16x16 -> pool -> 8x8
        # 8x8 -> pool -> 4x4
        # 128 * 4 * 4 = 2048
        
        # We will add an adaptive pool just in case image size varies
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        
        self.fc1 = nn.Linear(128 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        # Features extraction
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        
        # Flatten
        x = self.adaptive_pool(x)
        x = x.view(-1, 128 * 4 * 4)
        
        # Classification
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

    def get_first_conv_layer(self):
        return self.conv1
