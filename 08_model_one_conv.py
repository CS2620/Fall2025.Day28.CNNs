"""
08_model_one_conv.py - Single Convolutional Layer Network
==========================================================

LEARNING OBJECTIVES:
- Understand the benefit of adding even ONE convolutional layer
- See intermediate performance between fully connected and full CNN
- Demonstrate that convolution helps even in small amounts

ARCHITECTURE:
This model has ONE convolutional layer:
- Conv1: 32 filters, 3x3 kernel
- Max Pooling
- Flatten
- Fully connected layers

This shows what happens when we add our FIRST convolutional layer.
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
# MODEL DEFINITION - SINGLE CONVOLUTIONAL LAYER
# =============================================================================

class SingleConvNetwork(nn.Module):
    """
    A Neural Network with ONE Convolutional Layer.
    
    This is a stepping stone between:
    - Fully connected (no spatial understanding)
    - Full CNN (deep spatial hierarchies)
    
    Architecture:
    - Conv1: 1 → 32 channels, 3x3 kernel
    - ReLU activation
    - Max Pooling 2x2
    - Flatten
    - FC1: 32*13*13 → 128
    - FC2: 128 → 10
    
    WHAT DOES ONE CONV LAYER GIVE US?
    1. Detects simple local features (edges, gradients)
    2. Parameter sharing (same filter across image)
    3. Some translation invariance (via pooling)
    
    BUT IT'S LIMITED:
    1. Can only detect simple patterns
    2. No hierarchical feature learning
    3. Complex shapes require combining simple features
    """
    
    def __init__(self):
        super(SingleConvNetwork, self).__init__()
        
        # =====================================================================
        # SINGLE CONVOLUTIONAL LAYER
        # =====================================================================
        # This one layer can detect simple features like:
        # - Horizontal edges
        # - Vertical edges
        # - Diagonal lines
        # - Simple gradients
        #
        # But it CANNOT detect complex features like curves or loops
        # because those require combining multiple simple features
        #
        # Input: [batch, 1, 28, 28]
        # Output: [batch, 32, 26, 26]  (28-3+1=26)
        #
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=3,
            stride=1,
            padding=0
        )
        
        # =====================================================================
        # MAX POOLING
        # =====================================================================
        # Reduces spatial size and provides some translation invariance
        # Input: [batch, 32, 26, 26]
        # Output: [batch, 32, 13, 13]
        #
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # =====================================================================
        # FULLY CONNECTED LAYERS
        # =====================================================================
        # After pooling: 32 channels × 13 × 13 = 5,408 features
        # Much smaller than 784 for FC-only, thanks to pooling!
        #
        self.fc1 = nn.Linear(32 * 13 * 13, 128)
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        """
        Forward pass through the network.
        """
        
        # STEP 1: Convolutional layer
        # [batch, 1, 28, 28] → [batch, 32, 26, 26]
        x = self.conv1(x)
        x = F.relu(x)
        
        # STEP 2: Max pooling
        # [batch, 32, 26, 26] → [batch, 32, 13, 13]
        x = self.pool(x)
        
        # STEP 3: Flatten for fully connected layers
        # [batch, 32, 13, 13] → [batch, 5408]
        batch_size = x.size(0)
        x = x.view(batch_size, -1)
        
        # STEP 4: Fully connected layers
        x = self.fc1(x)
        x = F.relu(x)
        
        x = self.fc2(x)
        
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
    Train and evaluate the single convolutional layer network.
    """
    
    print("=" * 60)
    print("SINGLE CONVOLUTIONAL LAYER NETWORK")
    print("=" * 60)
    print(f"\nDevice: {DEVICE}")
    print("\nThis model has ONE convolutional layer.")
    print("It can detect simple features but not complex hierarchies.")
    
    # Load data
    print("\nLoading MNIST data...")
    train_loader, test_loader = load_data()
    
    # Create model
    model = SingleConvNetwork().to(DEVICE)
    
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
        loss_fn, optimizer, "Single Conv Network"
    )
    
    # Save model
    os.makedirs(MODEL_SAVE_DIRECTORY, exist_ok=True)
    save_path = os.path.join(MODEL_SAVE_DIRECTORY, 'model_one_conv.pth')
    torch.save(model.state_dict(), save_path)
    print(f"\nModel saved to: {save_path}")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY - SINGLE CONVOLUTIONAL LAYER")
    print("=" * 60)
    print(f"""
    Architecture: Conv(32) → Pool → FC(128) → FC(10)
    Parameters: {total_params:,}
    Final Test Accuracy: {history['test_acc'][-1]:.2f}%
    Training Time: {history['training_time']:.1f}s
    
    WHAT ONE CONV LAYER PROVIDES:
    1. ✓ Detects simple local patterns (edges)
    2. ✓ Weight sharing reduces parameters
    3. ✓ Some translation invariance
    
    WHAT ONE CONV LAYER LACKS:
    1. ✗ Cannot learn hierarchical features
    2. ✗ Complex shapes (curves, loops) are hard
    3. ✗ Limited receptive field
    
    This should perform BETTER than fully connected,
    but WORSE than the full 2-layer CNN!
    """)
    
    return model, history


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    model, history = main()
