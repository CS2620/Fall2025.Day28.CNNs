"""
06_run_complete.py - Complete CNN Pipeline
===========================================

LEARNING OBJECTIVES:
- See the entire workflow from data loading to evaluation
- Understand how all components work together
- Have a single script for demonstration purposes

This script combines all the steps:
1. Load and prepare MNIST data
2. Define and create the CNN model
3. Train the model
4. Evaluate on test data
5. Visualize results

RUN THIS SCRIPT FOR A COMPLETE DEMONSTRATION!
"""

# =============================================================================
# IMPORTS
# =============================================================================

# Standard library
import os
import time

# PyTorch core
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# Data handling
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Progress bar
from tqdm import tqdm

# Scikit-learn for metrics
from sklearn.metrics import confusion_matrix, classification_report


# =============================================================================
# CONFIGURATION - ALL SETTINGS IN ONE PLACE
# =============================================================================

# ---- Data Settings ----
DATA_DIRECTORY = './mnist_data'
BATCH_SIZE = 64

# ---- Model Settings ----
MODEL_SAVE_DIRECTORY = './saved_models'
MODEL_FILENAME = 'cnn_mnist_model.pth'

# ---- Training Settings ----
LEARNING_RATE = 0.001
NUMBER_OF_EPOCHS = 5

# ---- Device Selection ----
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---- MNIST Normalization ----
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


# =============================================================================
# STEP 1: CNN MODEL DEFINITION
# =============================================================================

class ConvolutionalNeuralNetwork(nn.Module):
    """
    Convolutional Neural Network for MNIST digit classification.
    
    Architecture:
    - Input: 28x28x1 grayscale images
    - Conv1: 32 filters, 3x3 → ReLU → MaxPool 2x2
    - Conv2: 64 filters, 3x3 → ReLU → MaxPool 2x2
    - Flatten → FC1 (1600→128) → ReLU → FC2 (128→10)
    - Output: 10 class scores
    """
    
    def __init__(self):
        super(ConvolutionalNeuralNetwork, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=0)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=0)
        
        # Pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Fully connected layers
        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        # Conv block 1: Conv → ReLU → Pool
        x = self.conv1(x)       # [batch, 1, 28, 28] → [batch, 32, 26, 26]
        x = F.relu(x)
        x = self.pool(x)        # [batch, 32, 26, 26] → [batch, 32, 13, 13]
        
        # Conv block 2: Conv → ReLU → Pool
        x = self.conv2(x)       # [batch, 32, 13, 13] → [batch, 64, 11, 11]
        x = F.relu(x)
        x = self.pool(x)        # [batch, 64, 11, 11] → [batch, 64, 5, 5]
        
        # Flatten
        x = x.view(x.size(0), -1)  # [batch, 64, 5, 5] → [batch, 1600]
        
        # Fully connected layers
        x = self.fc1(x)         # [batch, 1600] → [batch, 128]
        x = F.relu(x)
        x = self.fc2(x)         # [batch, 128] → [batch, 10]
        
        return x


# =============================================================================
# STEP 2: DATA LOADING
# =============================================================================

def prepare_data():
    """
    Prepare the MNIST training and test data loaders.
    
    Returns:
        tuple: (training_loader, test_loader, training_dataset, test_dataset)
    """
    
    print_header("STEP 1: LOADING MNIST DATA")
    
    # Define transformations
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))
    ])
    
    # Load datasets
    print("\nDownloading/Loading MNIST dataset...")
    
    training_dataset = datasets.MNIST(
        root=DATA_DIRECTORY,
        train=True,
        download=True,
        transform=transform
    )
    
    test_dataset = datasets.MNIST(
        root=DATA_DIRECTORY,
        train=False,
        download=True,
        transform=transform
    )
    
    # Create data loaders
    training_loader = DataLoader(
        dataset=training_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )
    
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )
    
    # Print summary
    print(f"\n✓ Training set: {len(training_dataset):,} images")
    print(f"✓ Test set: {len(test_dataset):,} images")
    print(f"✓ Image size: 28×28 pixels (grayscale)")
    print(f"✓ Number of classes: 10 (digits 0-9)")
    print(f"✓ Batch size: {BATCH_SIZE}")
    print(f"✓ Training batches: {len(training_loader):,}")
    
    return training_loader, test_loader, training_dataset, test_dataset


# =============================================================================
# STEP 3: MODEL CREATION
# =============================================================================

def create_model():
    """
    Create and initialize the CNN model.
    
    Returns:
        tuple: (model, loss_function, optimizer)
    """
    
    print_header("STEP 2: CREATING CNN MODEL")
    
    # Create model
    model = ConvolutionalNeuralNetwork()
    model = model.to(DEVICE)
    
    # Define loss function
    loss_function = nn.CrossEntropyLoss()
    
    # Define optimizer
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Print summary
    print(f"\n✓ Model created: ConvolutionalNeuralNetwork")
    print(f"✓ Device: {DEVICE}")
    print(f"✓ Total parameters: {total_params:,}")
    print(f"✓ Loss function: CrossEntropyLoss")
    print(f"✓ Optimizer: Adam (lr={LEARNING_RATE})")
    
    # Print architecture
    print(f"\nModel Architecture:")
    print("-" * 50)
    print(model)
    
    return model, loss_function, optimizer


# =============================================================================
# STEP 4: TRAINING
# =============================================================================

def train_model(model, training_loader, test_loader, loss_function, optimizer):
    """
    Train the CNN model.
    
    Returns:
        dict: Training history
    """
    
    print_header("STEP 3: TRAINING THE MODEL")
    
    print(f"\nTraining Configuration:")
    print(f"  • Epochs: {NUMBER_OF_EPOCHS}")
    print(f"  • Batch size: {BATCH_SIZE}")
    print(f"  • Learning rate: {LEARNING_RATE}")
    print(f"  • Device: {DEVICE}")
    print("\nStarting training...")
    
    # Initialize history
    history = {
        'train_loss': [], 'train_acc': [],
        'test_loss': [], 'test_acc': []
    }
    
    start_time = time.time()
    
    for epoch in range(NUMBER_OF_EPOCHS):
        
        # ---- Training Phase ----
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        # Progress bar for this epoch
        pbar = tqdm(training_loader, desc=f"Epoch {epoch+1}/{NUMBER_OF_EPOCHS}")
        
        for images, labels in pbar:
            # Move to device
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(images)
            loss = loss_function(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Track metrics
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_correct += (predicted == labels).sum().item()
            train_total += labels.size(0)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100*train_correct/train_total:.2f}%'
            })
        
        # ---- Testing Phase ----
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = loss_function(outputs, labels)
                
                test_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                test_correct += (predicted == labels).sum().item()
                test_total += labels.size(0)
        
        # Calculate epoch averages
        train_loss /= len(training_loader)
        train_acc = 100 * train_correct / train_total
        test_loss /= len(test_loader)
        test_acc = 100 * test_correct / test_total
        
        # Store history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        
        # Print epoch summary
        print(f"\n  Epoch {epoch+1} Complete:")
        print(f"    Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"    Test Loss:  {test_loss:.4f} | Test Acc:  {test_acc:.2f}%")
    
    total_time = time.time() - start_time
    
    print(f"\n✓ Training complete!")
    print(f"✓ Total time: {total_time:.1f} seconds")
    print(f"✓ Final test accuracy: {history['test_acc'][-1]:.2f}%")
    
    return history


# =============================================================================
# STEP 5: SAVE MODEL
# =============================================================================

def save_trained_model(model):
    """
    Save the trained model to disk.
    """
    
    print_header("STEP 4: SAVING MODEL")
    
    os.makedirs(MODEL_SAVE_DIRECTORY, exist_ok=True)
    save_path = os.path.join(MODEL_SAVE_DIRECTORY, MODEL_FILENAME)
    torch.save(model.state_dict(), save_path)
    
    print(f"\n✓ Model saved to: {save_path}")


# =============================================================================
# STEP 6: EVALUATION AND VISUALIZATION
# =============================================================================

def evaluate_and_visualize(model, test_loader, test_dataset, history):
    """
    Comprehensive evaluation and visualization.
    """
    
    print_header("STEP 5: EVALUATION AND VISUALIZATION")
    
    # Get all predictions
    print("\nGenerating predictions on test set...")
    
    all_labels = []
    all_preds = []
    
    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_labels.extend(labels.numpy())
            all_preds.extend(predicted.cpu().numpy())
    
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    
    # Calculate accuracy
    accuracy = 100 * np.sum(all_labels == all_preds) / len(all_labels)
    print(f"\n✓ Test Accuracy: {accuracy:.2f}%")
    
    # Create visualizations
    create_visualizations(history, all_labels, all_preds, model, test_dataset)
    
    # Print classification report
    print("\nPer-Class Performance:")
    print("-" * 60)
    print(classification_report(all_labels, all_preds, 
                               target_names=[f'Digit {i}' for i in range(10)]))
    
    return accuracy


def create_visualizations(history, labels, predictions, model, test_dataset):
    """
    Create all visualizations.
    """
    
    print("\nCreating visualizations...")
    
    # ---- 1. Training History ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    axes[0].plot(epochs, history['train_loss'], 'b-o', label='Training')
    axes[0].plot(epochs, history['test_loss'], 'r-o', label='Test')
    axes[0].set_title('Loss Over Training', fontsize=12)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(epochs, history['train_acc'], 'b-o', label='Training')
    axes[1].plot(epochs, history['test_acc'], 'r-o', label='Test')
    axes[1].set_title('Accuracy Over Training', fontsize=12)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([90, 100])
    
    plt.tight_layout()
    plt.savefig('01_training_history.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  ✓ Saved: 01_training_history.png")
    
    # ---- 2. Confusion Matrix ----
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(labels, predictions)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=range(10), yticklabels=range(10))
    plt.title('Confusion Matrix', fontsize=14)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig('02_confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  ✓ Saved: 02_confusion_matrix.png")
    
    # ---- 3. Sample Predictions ----
    fig, axes = plt.subplots(2, 10, figsize=(15, 4))
    
    # Find correct and incorrect predictions
    correct_idx = np.where(labels == predictions)[0][:10]
    incorrect_idx = np.where(labels != predictions)[0][:10]
    
    for i, idx in enumerate(correct_idx):
        img, lbl = test_dataset[idx]
        img = (img.numpy() * MNIST_STD) + MNIST_MEAN
        axes[0, i].imshow(img.squeeze(), cmap='gray')
        axes[0, i].set_title(f'{lbl}', color='green', fontsize=10)
        axes[0, i].axis('off')
    
    for i, idx in enumerate(incorrect_idx):
        img, lbl = test_dataset[idx]
        img = (img.numpy() * MNIST_STD) + MNIST_MEAN
        axes[1, i].imshow(img.squeeze(), cmap='gray')
        axes[1, i].set_title(f'T:{lbl} P:{predictions[idx]}', color='red', fontsize=9)
        axes[1, i].axis('off')
    
    axes[0, 0].set_ylabel('Correct', fontsize=12)
    axes[1, 0].set_ylabel('Incorrect', fontsize=12)
    
    plt.suptitle('Sample Predictions (Top: Correct, Bottom: Incorrect)', fontsize=14)
    plt.tight_layout()
    plt.savefig('03_sample_predictions.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("  ✓ Saved: 03_sample_predictions.png")


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def print_header(text):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(text)
    print("=" * 60)


def print_welcome():
    """Print welcome message."""
    print("\n" + "=" * 60)
    print("  CONVOLUTIONAL NEURAL NETWORK - COMPLETE PIPELINE")
    print("  MNIST Digit Classification")
    print("=" * 60)
    print(f"""
    This script demonstrates a complete CNN workflow:
    
    1. Load MNIST dataset (60,000 training, 10,000 test images)
    2. Create a CNN model
    3. Train the model for {NUMBER_OF_EPOCHS} epochs
    4. Save the trained model
    5. Evaluate and visualize results
    
    Device: {DEVICE}
    PyTorch Version: {torch.__version__}
    """)


def print_summary(accuracy, history):
    """Print final summary."""
    print_header("COMPLETE! FINAL SUMMARY")
    
    print(f"""
    ╔═══════════════════════════════════════════════════════════╗
    ║                    TRAINING RESULTS                       ║
    ╠═══════════════════════════════════════════════════════════╣
    ║  Final Test Accuracy:  {accuracy:.2f}%                           ║
    ║  Training Epochs:      {NUMBER_OF_EPOCHS}                                ║
    ║  Final Train Loss:     {history['train_loss'][-1]:.4f}                         ║
    ║  Final Test Loss:      {history['test_loss'][-1]:.4f}                         ║
    ╚═══════════════════════════════════════════════════════════╝
    
    Generated Files:
    ├── saved_models/cnn_mnist_model.pth  (trained model)
    ├── 01_training_history.png           (loss/accuracy curves)
    ├── 02_confusion_matrix.png           (confusion matrix)
    └── 03_sample_predictions.png         (example predictions)
    
    Key Takeaways:
    1. CNNs achieve high accuracy on MNIST (>98%)
    2. Training converges quickly (5 epochs is sufficient)
    3. Most errors are between visually similar digits
    4. The model generalizes well (train acc ≈ test acc)
    
    Next Steps for Students:
    • Experiment with different architectures
    • Try data augmentation
    • Add dropout for regularization
    • Test on your own handwritten digits!
    """)


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    """
    Main function - runs the complete CNN pipeline.
    """
    
    # Welcome message
    print_welcome()
    
    # Step 1: Load data
    training_loader, test_loader, training_dataset, test_dataset = prepare_data()
    
    # Step 2: Create model
    model, loss_function, optimizer = create_model()
    
    # Step 3: Train model
    history = train_model(
        model, training_loader, test_loader, 
        loss_function, optimizer
    )
    
    # Step 4: Save model
    save_trained_model(model)
    
    # Step 5: Evaluate and visualize
    accuracy = evaluate_and_visualize(model, test_loader, test_dataset, history)
    
    # Final summary
    print_summary(accuracy, history)
    
    return model, history


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    model, history = main()
