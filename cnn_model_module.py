"""
cnn_model_module.py - CNN Model Module
=======================================

This is a simplified module file that contains just the CNN model definition.
It's imported by other scripts (04_training.py, 05_evaluation.py, etc.)

This separation allows us to:
- Reuse the model definition across multiple scripts
- Keep the model code clean and focused
- Easily modify the architecture in one place
"""

# =============================================================================
# IMPORTS
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# CNN MODEL DEFINITION
# =============================================================================

class ConvolutionalNeuralNetwork(nn.Module):
    """
    A Convolutional Neural Network for MNIST digit classification.
    
    Architecture:
    - Conv1: 1 → 32 channels, 3x3 kernel
    - ReLU + MaxPool (2x2)
    - Conv2: 32 → 64 channels, 3x3 kernel
    - ReLU + MaxPool (2x2)
    - Flatten
    - FC1: 1600 → 128
    - ReLU
    - FC2: 128 → 10 (output)
    """
    
    def __init__(self):
        super(ConvolutionalNeuralNetwork, self).__init__()
        
        # Convolutional layers
        self.convolutional_layer_1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=3,
            stride=1,
            padding=0
        )
        
        self.convolutional_layer_2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=0
        )
        
        # Max pooling layer
        self.max_pooling_layer = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Fully connected layers
        self.fully_connected_layer_1 = nn.Linear(64 * 5 * 5, 128)
        self.fully_connected_layer_2 = nn.Linear(128, 10)
    
    def forward(self, input_tensor):
        # First conv block
        x = self.convolutional_layer_1(input_tensor)
        x = F.relu(x)
        x = self.max_pooling_layer(x)
        
        # Second conv block
        x = self.convolutional_layer_2(x)
        x = F.relu(x)
        x = self.max_pooling_layer(x)
        
        # Flatten
        batch_size = x.size(0)
        x = x.view(batch_size, -1)
        
        # Fully connected layers
        x = self.fully_connected_layer_1(x)
        x = F.relu(x)
        x = self.fully_connected_layer_2(x)
        
        return x
