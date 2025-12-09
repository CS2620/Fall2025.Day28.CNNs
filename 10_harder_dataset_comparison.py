"""
10_harder_dataset_comparison.py - Testing on Fashion-MNIST
===========================================================

LEARNING OBJECTIVES:
- Understand that CNNs don't always achieve near-perfect accuracy
- See how model architecture affects performance on harder tasks
- Compare Fashion-MNIST (harder) vs MNIST (easier)

WHY FASHION-MNIST?
MNIST digits are "too easy" - even simple models can achieve >95% accuracy.
Fashion-MNIST is a drop-in replacement with the same structure (28x28, 10 classes)
but much harder to classify:

    MNIST Classes:          Fashion-MNIST Classes:
    0: Zero                 0: T-shirt/top
    1: One                  1: Trouser
    2: Two                  2: Pullover
    3: Three                3: Dress
    4: Four                 4: Coat
    5: Five                 5: Sandal
    6: Six                  6: Shirt
    7: Seven                7: Sneaker
    8: Eight                8: Bag
    9: Nine                 9: Ankle boot

Fashion items are harder because:
- More visual complexity and variation
- Some classes look very similar (shirt vs t-shirt vs pullover)
- Less distinctive features than handwritten digits
- Real-world clothing has more variety than digits

EXPECTED RESULTS:
- MNIST: ~98-99% accuracy with our CNN
- Fashion-MNIST: ~88-92% accuracy with the SAME CNN
- This shows CNNs have limits and architecture matters!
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

LEARNING_RATE = 0.001
BATCH_SIZE = 64
NUMBER_OF_EPOCHS = 10  # More epochs for harder dataset

DATA_DIRECTORY = './fashion_mnist_data'
MODEL_SAVE_DIRECTORY = './saved_models'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Fashion-MNIST has different statistics than MNIST
FASHION_MNIST_MEAN = 0.2860
FASHION_MNIST_STD = 0.3530

# Class names for Fashion-MNIST
FASHION_CLASSES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]


# =============================================================================
# MODEL DEFINITIONS (Same as before for fair comparison)
# =============================================================================

class FullyConnectedNetwork(nn.Module):
    """Fully connected network - no convolution."""
    
    def __init__(self):
        super(FullyConnectedNetwork, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        return x


class SingleConvNetwork(nn.Module):
    """Single convolutional layer network."""
    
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


class FullCNN(nn.Module):
    """Full CNN with 2 convolutional layers."""
    
    def __init__(self):
        super(FullCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class ImprovedCNN(nn.Module):
    """
    Improved CNN with dropout and batch normalization.
    
    This shows that for harder datasets, we need:
    - More regularization (dropout)
    - Better training dynamics (batch norm)
    - Possibly deeper architectures
    """
    
    def __init__(self):
        super(ImprovedCNN, self).__init__()
        
        # Conv block 1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        # Conv block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        # Conv block 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout_conv = nn.Dropout2d(0.25)
        self.dropout_fc = nn.Dropout(0.5)
        
        # After 3 pooling operations: 28 -> 14 -> 7 -> 3
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 10)
    
    def forward(self, x):
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.dropout_conv(x)
        
        # Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.dropout_conv(x)
        
        # Block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self.dropout_conv(x)
        
        # FC layers
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout_fc(x)
        x = self.fc2(x)
        
        return x


# =============================================================================
# DATA LOADING
# =============================================================================

def load_fashion_mnist():
    """Load Fashion-MNIST dataset."""
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((FASHION_MNIST_MEAN,), (FASHION_MNIST_STD,))
    ])
    
    train_dataset = datasets.FashionMNIST(
        root=DATA_DIRECTORY, train=True, download=True, transform=transform
    )
    test_dataset = datasets.FashionMNIST(
        root=DATA_DIRECTORY, train=False, download=True, transform=transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    return train_loader, test_loader, train_dataset, test_dataset


# =============================================================================
# TRAINING FUNCTION
# =============================================================================

def train_model(model, train_loader, test_loader, loss_fn, optimizer, model_name):
    """Train a model and return history."""
    
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    
    print(f"\n{'='*60}")
    print(f"Training: {model_name}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    for epoch in range(NUMBER_OF_EPOCHS):
        # Training
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUMBER_OF_EPOCHS}", leave=False)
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
        
        # Testing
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
        
        history['train_loss'].append(train_loss / len(train_loader))
        history['train_acc'].append(100 * train_correct / train_total)
        history['test_loss'].append(test_loss / len(test_loader))
        history['test_acc'].append(100 * test_correct / test_total)
        
        print(f"Epoch {epoch+1}: Train: {history['train_acc'][-1]:.2f}%, "
              f"Test: {history['test_acc'][-1]:.2f}%")
    
    history['training_time'] = time.time() - start_time
    history['final_test_acc'] = history['test_acc'][-1]
    history['num_params'] = sum(p.numel() for p in model.parameters())
    
    return history


# =============================================================================
# VISUALIZATION
# =============================================================================

def visualize_fashion_samples(dataset):
    """Show sample images from Fashion-MNIST."""
    
    fig, axes = plt.subplots(2, 10, figsize=(15, 4))
    
    # Show 2 samples of each class
    samples_per_class = {i: [] for i in range(10)}
    
    for idx in range(len(dataset)):
        _, label = dataset[idx]
        if len(samples_per_class[label]) < 2:
            samples_per_class[label].append(idx)
        if all(len(v) >= 2 for v in samples_per_class.values()):
            break
    
    for class_idx in range(10):
        for row in range(2):
            idx = samples_per_class[class_idx][row]
            image, label = dataset[idx]
            image = (image.numpy() * FASHION_MNIST_STD) + FASHION_MNIST_MEAN
            
            ax = axes[row, class_idx]
            ax.imshow(image.squeeze(), cmap='gray')
            if row == 0:
                ax.set_title(FASHION_CLASSES[class_idx], fontsize=8)
            ax.axis('off')
    
    plt.suptitle('Fashion-MNIST Dataset Samples', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('fashion_mnist_samples.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: fashion_mnist_samples.png")


def plot_comparison(histories, model_names):
    """Plot training comparison."""
    
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, NUMBER_OF_EPOCHS + 1)
    
    # Test Accuracy
    ax1 = axes[0]
    for i, (history, name) in enumerate(zip(histories, model_names)):
        ax1.plot(epochs, history['test_acc'], color=colors[i], 
                marker='o', linewidth=2, label=name, markersize=4)
    ax1.set_title('Test Accuracy on Fashion-MNIST', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy (%)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([70, 95])
    
    # Test Loss
    ax2 = axes[1]
    for i, (history, name) in enumerate(zip(histories, model_names)):
        ax2.plot(epochs, history['test_loss'], color=colors[i], 
                marker='o', linewidth=2, label=name, markersize=4)
    ax2.set_title('Test Loss on Fashion-MNIST', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('Architecture Comparison on Harder Dataset (Fashion-MNIST)', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('fashion_mnist_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: fashion_mnist_comparison.png")


def plot_final_summary(histories, model_names):
    """Bar chart of final accuracies."""
    
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    accuracies = [h['final_test_acc'] for h in histories]
    x = np.arange(len(model_names))
    
    bars = ax.bar(x, accuracies, color=colors, edgecolor='black', linewidth=1.5)
    
    # Add value labels
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
               f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    # Add reference line for MNIST CNN accuracy
    ax.axhline(y=99, color='gray', linestyle='--', linewidth=2, alpha=0.7)
    ax.text(len(model_names)-0.5, 99.3, 'MNIST CNN (~99%)', 
            fontsize=10, color='gray', style='italic')
    
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=10)
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Final Accuracy on Fashion-MNIST\n(Notice: Much Lower Than MNIST!)', 
                 fontsize=14, fontweight='bold')
    ax.set_ylim([75, 102])
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('fashion_mnist_final_accuracy.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: fashion_mnist_final_accuracy.png")


def show_difficult_examples(model, test_loader, test_dataset):
    """Show examples that the model got wrong."""
    
    model.eval()
    
    wrong_predictions = []
    
    with torch.no_grad():
        for idx, (image, label) in enumerate(test_dataset):
            if len(wrong_predictions) >= 20:
                break
            
            image_tensor = image.unsqueeze(0).to(DEVICE)
            output = model(image_tensor)
            _, predicted = torch.max(output, 1)
            
            if predicted.item() != label:
                wrong_predictions.append({
                    'image': image,
                    'true': label,
                    'pred': predicted.item(),
                    'confidence': F.softmax(output, dim=1)[0][predicted.item()].item()
                })
    
    # Plot wrong predictions
    fig, axes = plt.subplots(2, 10, figsize=(15, 4))
    
    for i, wrong in enumerate(wrong_predictions[:20]):
        row = i // 10
        col = i % 10
        
        image = (wrong['image'].numpy() * FASHION_MNIST_STD) + FASHION_MNIST_MEAN
        ax = axes[row, col]
        ax.imshow(image.squeeze(), cmap='gray')
        ax.set_title(f"T:{FASHION_CLASSES[wrong['true']][:4]}\n"
                    f"P:{FASHION_CLASSES[wrong['pred']][:4]}", 
                    fontsize=7, color='red')
        ax.axis('off')
    
    plt.suptitle('Examples the CNN Got WRONG on Fashion-MNIST\n'
                 '(True label vs Predicted)', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig('fashion_mnist_errors.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: fashion_mnist_errors.png")


def print_class_accuracy(model, test_loader):
    """Print per-class accuracy to show which classes are hard."""
    
    model.eval()
    
    class_correct = {i: 0 for i in range(10)}
    class_total = {i: 0 for i in range(10)}
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            for i in range(len(labels)):
                label = labels[i].item()
                class_total[label] += 1
                if predicted[i].item() == label:
                    class_correct[label] += 1
    
    print("\n" + "=" * 60)
    print("PER-CLASS ACCURACY (Fashion-MNIST)")
    print("=" * 60)
    print(f"\n{'Class':<15} {'Accuracy':>10} {'Correct/Total':>15}")
    print("-" * 45)
    
    for i in range(10):
        acc = 100 * class_correct[i] / class_total[i]
        bar = '█' * int(acc / 5) + '░' * (20 - int(acc / 5))
        print(f"{FASHION_CLASSES[i]:<15} {acc:>9.1f}% {class_correct[i]:>6}/{class_total[i]:<6} {bar}")
    
    print("-" * 45)
    
    # Find hardest classes
    accuracies = [(i, 100 * class_correct[i] / class_total[i]) for i in range(10)]
    accuracies.sort(key=lambda x: x[1])
    
    print(f"\nHardest classes to classify:")
    for i, (cls, acc) in enumerate(accuracies[:3]):
        print(f"  {i+1}. {FASHION_CLASSES[cls]}: {acc:.1f}%")
    
    print(f"\nEasiest classes to classify:")
    for i, (cls, acc) in enumerate(accuracies[-3:][::-1]):
        print(f"  {i+1}. {FASHION_CLASSES[cls]}: {acc:.1f}%")


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    """Run the harder dataset comparison."""
    
    print("=" * 70)
    print("HARDER DATASET: FASHION-MNIST")
    print("=" * 70)
    print(f"""
    Fashion-MNIST is a more challenging benchmark than MNIST digits.
    
    While our CNN achieved ~99% on MNIST, expect ~88-92% on Fashion-MNIST.
    This shows that:
    - CNNs are not perfect
    - Some image classification tasks are genuinely hard
    - Architecture and regularization matter more for hard tasks
    
    Device: {DEVICE}
    Epochs: {NUMBER_OF_EPOCHS}
    """)
    
    # Load data
    print("Loading Fashion-MNIST dataset...")
    train_loader, test_loader, train_dataset, test_dataset = load_fashion_mnist()
    print(f"Training set: {len(train_dataset):,} images")
    print(f"Test set: {len(test_dataset):,} images")
    
    # Show samples
    print("\nVisualizing Fashion-MNIST samples...")
    visualize_fashion_samples(train_dataset)
    
    # Train models
    histories = []
    models = []
    model_names = ['FC Network', '1 Conv Layer', '2 Conv Layers (CNN)', 'Improved CNN']
    
    loss_fn = nn.CrossEntropyLoss()
    
    # Model 1: Fully Connected
    model1 = FullyConnectedNetwork().to(DEVICE)
    optimizer1 = optim.Adam(model1.parameters(), lr=LEARNING_RATE)
    histories.append(train_model(model1, train_loader, test_loader, 
                                 loss_fn, optimizer1, "Fully Connected"))
    models.append(model1)
    
    # Model 2: Single Conv
    model2 = SingleConvNetwork().to(DEVICE)
    optimizer2 = optim.Adam(model2.parameters(), lr=LEARNING_RATE)
    histories.append(train_model(model2, train_loader, test_loader, 
                                 loss_fn, optimizer2, "Single Conv Layer"))
    models.append(model2)
    
    # Model 3: Full CNN
    model3 = FullCNN().to(DEVICE)
    optimizer3 = optim.Adam(model3.parameters(), lr=LEARNING_RATE)
    histories.append(train_model(model3, train_loader, test_loader, 
                                 loss_fn, optimizer3, "Full CNN (2 Conv)"))
    models.append(model3)
    
    # Model 4: Improved CNN with dropout
    model4 = ImprovedCNN().to(DEVICE)
    optimizer4 = optim.Adam(model4.parameters(), lr=LEARNING_RATE)
    histories.append(train_model(model4, train_loader, test_loader, 
                                 loss_fn, optimizer4, "Improved CNN (w/ Dropout)"))
    models.append(model4)
    
    # Visualizations
    print("\n" + "=" * 70)
    print("CREATING VISUALIZATIONS")
    print("=" * 70)
    
    plot_comparison(histories, model_names)
    plot_final_summary(histories, model_names)
    
    # Use best model for error analysis
    best_model_idx = np.argmax([h['final_test_acc'] for h in histories])
    best_model = models[best_model_idx]
    
    show_difficult_examples(best_model, test_loader, test_dataset)
    print_class_accuracy(best_model, test_loader)
    
    # Summary
    print("\n" + "=" * 70)
    print("COMPARISON: MNIST vs FASHION-MNIST")
    print("=" * 70)
    
    print(f"""
    ┌─────────────────────────────────────────────────────────────────────┐
    │                    DATASET DIFFICULTY COMPARISON                     │
    ├─────────────────────────────────────────────────────────────────────┤
    │  Dataset          │  Full CNN Accuracy  │  Difficulty Level         │
    ├───────────────────┼─────────────────────┼───────────────────────────┤
    │  MNIST (digits)   │     ~98-99%         │  Easy (benchmark)         │
    │  Fashion-MNIST    │     ~88-92%         │  Moderate                 │
    │  CIFAR-10 (color) │     ~70-85%         │  Hard (needs deeper CNN)  │
    │  ImageNet         │     ~70-80%         │  Very Hard (needs ResNet) │
    └─────────────────────────────────────────────────────────────────────┘
    
    KEY TAKEAWAYS:
    
    1. CNNs don't always get everything right!
       - Fashion-MNIST shows 7-10% error rate even with good CNN
       - Some classes (Shirt vs Pullover vs Coat) are inherently confusing
    
    2. Harder datasets need better techniques:
       - More convolutional layers
       - Dropout for regularization
       - Batch normalization for stable training
       - Data augmentation (not shown here)
    
    3. Architecture matters MORE for harder tasks:
       - On MNIST: FC vs CNN difference is small (~2-3%)
       - On Fashion-MNIST: FC vs CNN difference is larger (~5-8%)
    
    4. Real-world images are even harder:
       - Fashion-MNIST is still grayscale, 28x28
       - Real photos have color, higher resolution, backgrounds, etc.
       - State-of-the-art uses much deeper networks (ResNet, etc.)
    
    CONCLUSION:
    ───────────────────────────────────────────────────────────────────────
    MNIST is a great learning dataset, but don't let its high accuracy
    fool you into thinking image classification is "solved"!
    """)
    
    # Save models
    os.makedirs(MODEL_SAVE_DIRECTORY, exist_ok=True)
    for model, name in zip(models, ['fashion_fc', 'fashion_1conv', 
                                     'fashion_2conv', 'fashion_improved']):
        torch.save(model.state_dict(), 
                  os.path.join(MODEL_SAVE_DIRECTORY, f'{name}.pth'))
    
    print("\nModels saved to saved_models/")
    print("\nGenerated visualizations:")
    print("  - fashion_mnist_samples.png")
    print("  - fashion_mnist_comparison.png")
    print("  - fashion_mnist_final_accuracy.png")
    print("  - fashion_mnist_errors.png")
    
    return histories, models


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    histories, models = main()
