"""
07_model_no_conv.py - Fully Connected Network (No Convolution)
==============================================================

LEARNING OBJECTIVES:
- Understand the baseline performance without convolution
- See what a "perceptron-style" approach looks like for image classification
- Demonstrate the limitations of treating images as flat vectors

ARCHITECTURE:
This model has NO convolutional layers. It's essentially a multi-layer perceptron:
- Flatten the 28x28 image into 784 features
- Fully connected layers only
- Similar parameter count to our CNN for fair comparison

This represents what you might build if you only knew about perceptrons!
"""

# =============================================================================
# IMPORTS
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from tqdm import tqdm
import matplotlib.pyplot as plt
import time
import os


# =============================================================================
# CONFIGURATION
# =============================================================================

# Training settings
LEARNING_RATE = 0.001
BATCH_SIZE = 64
NUMBER_OF_EPOCHS = 5

# Data and model paths
DATA_DIRECTORY = './mnist_data'
MODEL_SAVE_DIRECTORY = './saved_models'

# Device selection
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# MNIST normalization
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


# =============================================================================
# MODEL DEFINITION - NO CONVOLUTION (Fully Connected Only)
# =============================================================================

class FullyConnectedNetwork(nn.Module):
    """
    A Fully Connected Network (Multi-Layer Perceptron) for MNIST.
    
    This model has NO convolutional layers. It treats the image as a 
    flat vector of 784 pixels, losing all spatial information.
    
    Architecture:
    - Input: 784 (28*28 flattened)
    - Hidden Layer 1: 512 neurons
    - Hidden Layer 2: 256 neurons  
    - Hidden Layer 3: 128 neurons
    - Output: 10 classes
    
    Total parameters: ~475,000 (more than our CNN!)
    
    LIMITATION: This network treats each pixel independently.
    It has no concept of:
    - Local patterns (edges, curves)
    - Spatial relationships (which pixels are neighbors)
    - Translation invariance (a "7" shifted slightly is different)
    """
    
    def __init__(self):
        super(FullyConnectedNetwork, self).__init__()
        
        # =====================================================================
        # FLATTEN OPERATION
        # =====================================================================
        # We'll flatten the 28x28 image in the forward pass
        # Input: [batch, 1, 28, 28] → [batch, 784]
        
        # =====================================================================
        # FULLY CONNECTED LAYER 1
        # =====================================================================
        # Takes all 784 pixels as input
        # Every pixel is connected to every neuron in this layer
        # This means the network must learn from scratch which pixels matter
        # 
        # Parameters: 784 * 512 + 512 = 401,920
        #
        self.fc1 = nn.Linear(
            in_features=28 * 28,    # 784 input pixels
            out_features=512        # 512 neurons in hidden layer
        )
        
        # =====================================================================
        # FULLY CONNECTED LAYER 2
        # =====================================================================
        # Parameters: 512 * 256 + 256 = 131,328
        #
        self.fc2 = nn.Linear(
            in_features=512,
            out_features=256
        )
        
        # =====================================================================
        # FULLY CONNECTED LAYER 3
        # =====================================================================
        # Parameters: 256 * 128 + 128 = 32,896
        #
        self.fc3 = nn.Linear(
            in_features=256,
            out_features=128
        )
        
        # =====================================================================
        # OUTPUT LAYER
        # =====================================================================
        # Parameters: 128 * 10 + 10 = 1,290
        #
        self.fc4 = nn.Linear(
            in_features=128,
            out_features=10          # 10 digit classes
        )
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Note: We flatten the image immediately, losing spatial structure!
        """
        
        # STEP 1: Flatten the image
        # [batch, 1, 28, 28] → [batch, 784]
        # This is where we LOSE spatial information!
        batch_size = x.size(0)
        x = x.view(batch_size, -1)  # Flatten to 784
        
        # STEP 2: Pass through fully connected layers
        x = self.fc1(x)
        x = F.relu(x)
        
        x = self.fc2(x)
        x = F.relu(x)
        
        x = self.fc3(x)
        x = F.relu(x)
        
        # STEP 3: Output layer (no activation - handled by loss function)
        x = self.fc4(x)
        
        return x


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data():
    """Load MNIST training and test data."""
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))
    ])
    
    train_dataset = datasets.MNIST(
        root=DATA_DIRECTORY, train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=DATA_DIRECTORY, train=False, download=True, transform=transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    return train_loader, test_loader


# =============================================================================
# TRAINING FUNCTION
# =============================================================================

def train_model(model, train_loader, test_loader, loss_fn, optimizer, model_name):
    """
    Train the model and return training history.
    """
    
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    
    print(f"\nTraining {model_name}...")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("-" * 50)
    
    start_time = time.time()
    
    for epoch in range(NUMBER_OF_EPOCHS):
        # Training phase
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUMBER_OF_EPOCHS}")
        for images, labels in pbar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_correct += (predicted == labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 
                            'acc': f'{100*train_correct/train_total:.2f}%'})
        
        # Testing phase
        model.eval()
        test_loss, test_correct, test_total = 0, 0, 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = loss_fn(outputs, labels)
                
                test_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                test_correct += (predicted == labels).sum().item()
                test_total += labels.size(0)
        
        # Store history
        history['train_loss'].append(train_loss / len(train_loader))
        history['train_acc'].append(100 * train_correct / train_total)
        history['test_loss'].append(test_loss / len(test_loader))
        history['test_acc'].append(100 * test_correct / test_total)
        
        print(f"  Epoch {epoch+1}: Train Acc: {history['train_acc'][-1]:.2f}%, "
              f"Test Acc: {history['test_acc'][-1]:.2f}%")
    
    total_time = time.time() - start_time
    history['training_time'] = total_time
    
    print(f"\nTraining complete in {total_time:.1f}s")
    print(f"Final Test Accuracy: {history['test_acc'][-1]:.2f}%")
    
    return history


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    """
    Train and evaluate the fully connected network (no convolution).
    """
    
    print("=" * 60)
    print("FULLY CONNECTED NETWORK (NO CONVOLUTION)")
    print("=" * 60)
    print(f"\nDevice: {DEVICE}")
    print("\nThis model treats images as flat vectors of pixels.")
    print("It has NO convolutional layers and loses all spatial information.")
    
    # Load data
    print("\nLoading MNIST data...")
    train_loader, test_loader = load_data()
    
    # Create model
    model = FullyConnectedNetwork().to(DEVICE)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel Architecture:")
    print(model)
    print(f"\nTotal Parameters: {total_params:,}")
    
    # Loss and optimizer
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Train
    history = train_model(
        model, train_loader, test_loader, 
        loss_fn, optimizer, "Fully Connected Network"
    )
    
    # Save model
    os.makedirs(MODEL_SAVE_DIRECTORY, exist_ok=True)
    save_path = os.path.join(MODEL_SAVE_DIRECTORY, 'model_no_conv.pth')
    torch.save(model.state_dict(), save_path)
    print(f"\nModel saved to: {save_path}")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY - FULLY CONNECTED (NO CONVOLUTION)")
    print("=" * 60)
    print(f"""
    Architecture: Flatten → FC(512) → FC(256) → FC(128) → FC(10)
    Parameters: {total_params:,}
    Final Test Accuracy: {history['test_acc'][-1]:.2f}%
    Training Time: {history['training_time']:.1f}s
    
    LIMITATIONS OF THIS APPROACH:
    1. Loses all spatial information when flattening
    2. Every pixel treated independently
    3. No translation invariance (shifted digit = different input)
    4. Requires more parameters than CNN
    5. Harder to generalize to new variations
    
    Compare this with the CNN results to see the improvement!
    """)
    
    return model, history


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    model, history = main()
