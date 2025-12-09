"""
09_compare_architectures.py - Compare All Model Architectures
==============================================================

LEARNING OBJECTIVES:
- Train and compare three different architectures on the same data
- Visualize the performance differences
- Understand why CNNs outperform fully connected networks for images

MODELS COMPARED:
1. Fully Connected (No Convolution) - Baseline
2. Single Convolutional Layer - Intermediate
3. Full CNN (2 Conv Layers) - Our main model

This script trains all three models and creates comparison visualizations.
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
import numpy as np
import time
import os


# =============================================================================
# CONFIGURATION
# =============================================================================

# Training settings - same for all models for fair comparison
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
# MODEL 1: FULLY CONNECTED (NO CONVOLUTION)
# =============================================================================

class FullyConnectedNetwork(nn.Module):
    """
    Multi-layer perceptron with NO convolutional layers.
    Treats the image as a flat vector of 784 pixels.
    """
    
    def __init__(self):
        super(FullyConnectedNetwork, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        return x


# =============================================================================
# MODEL 2: SINGLE CONVOLUTIONAL LAYER
# =============================================================================

class SingleConvNetwork(nn.Module):
    """
    Network with ONE convolutional layer.
    Can detect simple features but not complex hierarchies.
    """
    
    def __init__(self):
        super(SingleConvNetwork, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 13 * 13, 128)
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# =============================================================================
# MODEL 3: FULL CNN (TWO CONVOLUTIONAL LAYERS)
# =============================================================================

class FullCNN(nn.Module):
    """
    Full CNN with TWO convolutional layers.
    Can learn hierarchical features (simple → complex).
    """
    
    def __init__(self):
        super(FullCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # [batch, 32, 13, 13]
        x = self.pool(F.relu(self.conv2(x)))  # [batch, 64, 5, 5]
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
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
    Train a model and return its training history.
    """
    
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    
    print(f"\n{'='*60}")
    print(f"Training: {model_name}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    for epoch in range(NUMBER_OF_EPOCHS):
        # Training phase
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUMBER_OF_EPOCHS}", 
                   leave=False)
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
        
        print(f"Epoch {epoch+1}: Train Acc: {history['train_acc'][-1]:.2f}%, "
              f"Test Acc: {history['test_acc'][-1]:.2f}%")
    
    history['training_time'] = time.time() - start_time
    history['final_test_acc'] = history['test_acc'][-1]
    history['num_params'] = sum(p.numel() for p in model.parameters())
    
    return history


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def plot_training_comparison(histories, model_names):
    """
    Create comparison plots for all models.
    """
    
    colors = ['#e74c3c', '#3498db', '#2ecc71']  # Red, Blue, Green
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    epochs = range(1, NUMBER_OF_EPOCHS + 1)
    
    # Plot 1: Training Loss
    ax1 = axes[0, 0]
    for i, (history, name) in enumerate(zip(histories, model_names)):
        ax1.plot(epochs, history['train_loss'], color=colors[i], 
                marker='o', linewidth=2, label=name)
    ax1.set_title('Training Loss Comparison', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Test Loss
    ax2 = axes[0, 1]
    for i, (history, name) in enumerate(zip(histories, model_names)):
        ax2.plot(epochs, history['test_loss'], color=colors[i], 
                marker='o', linewidth=2, label=name)
    ax2.set_title('Test Loss Comparison', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Training Accuracy
    ax3 = axes[1, 0]
    for i, (history, name) in enumerate(zip(histories, model_names)):
        ax3.plot(epochs, history['train_acc'], color=colors[i], 
                marker='o', linewidth=2, label=name)
    ax3.set_title('Training Accuracy Comparison', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Accuracy (%)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Test Accuracy
    ax4 = axes[1, 1]
    for i, (history, name) in enumerate(zip(histories, model_names)):
        ax4.plot(epochs, history['test_acc'], color=colors[i], 
                marker='o', linewidth=2, label=name)
    ax4.set_title('Test Accuracy Comparison', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Accuracy (%)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle('Architecture Comparison: From Perceptron to CNN', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('architecture_comparison_training.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nSaved: architecture_comparison_training.png")


def plot_final_comparison(histories, model_names):
    """
    Create a bar chart comparing final results.
    """
    
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot 1: Final Test Accuracy
    ax1 = axes[0]
    accuracies = [h['final_test_acc'] for h in histories]
    bars1 = ax1.bar(model_names, accuracies, color=colors, edgecolor='black')
    ax1.set_title('Final Test Accuracy', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_ylim([min(accuracies) - 2, 100])
    
    # Add value labels on bars
    for bar, acc in zip(bars1, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    # Plot 2: Number of Parameters
    ax2 = axes[1]
    params = [h['num_params'] for h in histories]
    bars2 = ax2.bar(model_names, [p/1000 for p in params], color=colors, edgecolor='black')
    ax2.set_title('Number of Parameters', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Parameters (thousands)')
    
    for bar, p in zip(bars2, params):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f'{p:,}', ha='center', va='bottom', fontsize=9)
    
    # Plot 3: Training Time
    ax3 = axes[2]
    times = [h['training_time'] for h in histories]
    bars3 = ax3.bar(model_names, times, color=colors, edgecolor='black')
    ax3.set_title('Training Time', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Time (seconds)')
    
    for bar, t in zip(bars3, times):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{t:.1f}s', ha='center', va='bottom')
    
    plt.suptitle('Model Comparison Summary', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('architecture_comparison_summary.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("Saved: architecture_comparison_summary.png")


def print_comparison_table(histories, model_names):
    """
    Print a formatted comparison table.
    """
    
    print("\n" + "=" * 80)
    print("ARCHITECTURE COMPARISON RESULTS")
    print("=" * 80)
    
    print(f"\n{'Model':<30} {'Parameters':>15} {'Test Acc':>12} {'Time':>10}")
    print("-" * 70)
    
    for history, name in zip(histories, model_names):
        print(f"{name:<30} {history['num_params']:>15,} "
              f"{history['final_test_acc']:>11.2f}% {history['training_time']:>9.1f}s")
    
    print("-" * 70)
    
    # Calculate improvements
    fc_acc = histories[0]['final_test_acc']
    one_conv_acc = histories[1]['final_test_acc']
    full_cnn_acc = histories[2]['final_test_acc']
    
    print(f"\n{'IMPROVEMENTS:'}")
    print(f"  • Adding 1st Conv Layer: +{one_conv_acc - fc_acc:.2f}% accuracy")
    print(f"  • Adding 2nd Conv Layer: +{full_cnn_acc - one_conv_acc:.2f}% accuracy")
    print(f"  • Full CNN vs FC Network: +{full_cnn_acc - fc_acc:.2f}% accuracy")


def explain_results():
    """
    Print explanation of the results.
    """
    
    print("\n" + "=" * 80)
    print("WHY DOES THE CNN PERFORM BETTER?")
    print("=" * 80)
    
    explanation = """
    1. FULLY CONNECTED NETWORK (Worst Performance)
       ─────────────────────────────────────────────
       • Treats image as flat vector of 784 independent pixels
       • No understanding of spatial relationships
       • A "7" in the corner looks completely different than in the center
       • Must learn separate weights for every pixel position
       • Many parameters but inefficient use of them
    
    2. SINGLE CONV LAYER (Better)
       ─────────────────────────────────────────────
       • Can detect simple features (edges, gradients)
       • Same filter applied across entire image (weight sharing)
       • Pooling provides some translation invariance
       • BUT: Can only see simple patterns, not combinations
       • A "7" requires combining a horizontal line and diagonal line
    
    3. FULL CNN - 2 CONV LAYERS (Best)
       ─────────────────────────────────────────────
       • First layer: Detects simple features (edges)
       • Second layer: Combines simple features into complex ones
       • Can represent "7" as combination of line + diagonal
       • Hierarchical feature learning mimics human vision
       • More translation invariant (recognizes digit anywhere)
       • Fewer parameters but used more efficiently!
    
    KEY INSIGHT:
    ───────────────────────────────────────────────────────────────────────────
    CNNs work better for images because they exploit the STRUCTURE of images:
    • Local patterns matter (neighboring pixels are related)
    • Same patterns appear at different locations
    • Complex features are combinations of simple features
    
    Fully connected networks ignore all this structure and must learn
    everything from scratch, which is less efficient and less effective.
    """
    
    print(explanation)


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    """
    Train all three models and compare their performance.
    """
    
    print("=" * 80)
    print("ARCHITECTURE COMPARISON: FROM PERCEPTRON TO CNN")
    print("=" * 80)
    print(f"\nDevice: {DEVICE}")
    print(f"Training each model for {NUMBER_OF_EPOCHS} epochs")
    print("\nWe will train and compare:")
    print("  1. Fully Connected Network (no convolution)")
    print("  2. Single Convolutional Layer Network")
    print("  3. Full CNN (2 convolutional layers)")
    
    # Load data
    print("\nLoading MNIST data...")
    train_loader, test_loader = load_data()
    print(f"Training set: 60,000 images")
    print(f"Test set: 10,000 images")
    
    # Store results
    histories = []
    model_names = [
        "Fully Connected\n(No Conv)",
        "Single Conv\nLayer",
        "Full CNN\n(2 Conv Layers)"
    ]
    
    # =========================================================================
    # MODEL 1: Fully Connected
    # =========================================================================
    model1 = FullyConnectedNetwork().to(DEVICE)
    optimizer1 = optim.Adam(model1.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    
    history1 = train_model(model1, train_loader, test_loader, 
                          loss_fn, optimizer1, "Fully Connected (No Conv)")
    histories.append(history1)
    
    # =========================================================================
    # MODEL 2: Single Conv Layer
    # =========================================================================
    model2 = SingleConvNetwork().to(DEVICE)
    optimizer2 = optim.Adam(model2.parameters(), lr=LEARNING_RATE)
    
    history2 = train_model(model2, train_loader, test_loader, 
                          loss_fn, optimizer2, "Single Conv Layer")
    histories.append(history2)
    
    # =========================================================================
    # MODEL 3: Full CNN
    # =========================================================================
    model3 = FullCNN().to(DEVICE)
    optimizer3 = optim.Adam(model3.parameters(), lr=LEARNING_RATE)
    
    history3 = train_model(model3, train_loader, test_loader, 
                          loss_fn, optimizer3, "Full CNN (2 Conv Layers)")
    histories.append(history3)
    
    # =========================================================================
    # VISUALIZATIONS AND ANALYSIS
    # =========================================================================
    
    print("\n" + "=" * 80)
    print("CREATING VISUALIZATIONS")
    print("=" * 80)
    
    # Create comparison plots
    plot_training_comparison(histories, model_names)
    plot_final_comparison(histories, model_names)
    
    # Print comparison table
    print_comparison_table(histories, model_names)
    
    # Explain results
    explain_results()
    
    # Save models
    os.makedirs(MODEL_SAVE_DIRECTORY, exist_ok=True)
    torch.save(model1.state_dict(), os.path.join(MODEL_SAVE_DIRECTORY, 'comparison_fc.pth'))
    torch.save(model2.state_dict(), os.path.join(MODEL_SAVE_DIRECTORY, 'comparison_1conv.pth'))
    torch.save(model3.state_dict(), os.path.join(MODEL_SAVE_DIRECTORY, 'comparison_2conv.pth'))
    
    print("\n" + "=" * 80)
    print("COMPARISON COMPLETE!")
    print("=" * 80)
    print("""
    Generated Files:
    ├── architecture_comparison_training.png  (training curves)
    ├── architecture_comparison_summary.png   (bar chart comparison)
    └── saved_models/
        ├── comparison_fc.pth
        ├── comparison_1conv.pth
        └── comparison_2conv.pth
    
    CONCLUSION:
    The Full CNN outperforms simpler architectures because it can:
    1. Detect local patterns with convolutional filters
    2. Build hierarchical representations (simple → complex)
    3. Share weights across the image (efficiency)
    4. Achieve translation invariance via pooling
    
    This is why CNNs are the standard for image processing tasks!
    """)
    
    return histories, model_names


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    histories, model_names = main()
