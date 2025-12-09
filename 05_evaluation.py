"""
05_evaluation.py - Evaluating the Trained CNN
==============================================

LEARNING OBJECTIVES:
- Understand how to evaluate machine learning models
- Learn to interpret confusion matrices
- Visualize correct and incorrect predictions
- Analyze model errors to understand limitations

EVALUATION METRICS:
- Accuracy: Percentage of correct predictions
- Confusion Matrix: Shows which classes get confused with each other
- Per-class metrics: Precision, recall, F1-score for each digit
"""

# =============================================================================
# IMPORTS
# =============================================================================

# PyTorch
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Numerical operations
import numpy as np

# Scikit-learn for evaluation metrics
from sklearn.metrics import confusion_matrix, classification_report

# Import our model
from cnn_model_module import ConvolutionalNeuralNetwork

# OS for file paths
import os


# =============================================================================
# CONFIGURATION
# =============================================================================

# Data directory
DATA_DIRECTORY = './mnist_data'

# Model save directory
MODEL_SAVE_DIRECTORY = './saved_models'

# Device selection
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Batch size for evaluation
BATCH_SIZE = 64

# MNIST normalization values
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


# =============================================================================
# DATA LOADING
# =============================================================================

def load_test_data():
    """
    Load the MNIST test dataset.
    
    Returns:
        tuple: (test_loader, test_dataset)
    """
    
    print("=" * 60)
    print("LOADING TEST DATA")
    print("=" * 60)
    
    # Define transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))
    ])
    
    # Load test dataset
    test_dataset = datasets.MNIST(
        root=DATA_DIRECTORY,
        train=False,
        download=True,
        transform=transform
    )
    
    # Create data loader
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )
    
    print(f"\nTest set size: {len(test_dataset)} images")
    
    return test_loader, test_dataset


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_trained_model():
    """
    Load the trained CNN model from disk.
    
    Returns:
        model: The loaded CNN model
    """
    
    print("\n" + "=" * 60)
    print("LOADING TRAINED MODEL")
    print("=" * 60)
    
    # Model file path
    model_path = os.path.join(MODEL_SAVE_DIRECTORY, 'cnn_mnist_model.pth')
    
    # Check if model file exists
    if not os.path.exists(model_path):
        print(f"\nERROR: Model file not found at {model_path}")
        print("Please run 04_training.py first to train and save the model.")
        return None
    
    # Create model instance
    model = ConvolutionalNeuralNetwork()
    
    # Load trained weights
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    
    # Move to device and set to evaluation mode
    model = model.to(DEVICE)
    model.eval()
    
    print(f"\nModel loaded from: {model_path}")
    print(f"Device: {DEVICE}")
    
    return model


# =============================================================================
# COMPREHENSIVE EVALUATION
# =============================================================================

def get_all_predictions(model, test_loader):
    """
    Get predictions for all images in the test set.
    
    Parameters:
        model: The trained CNN model
        test_loader: DataLoader for test data
        
    Returns:
        tuple: (all_labels, all_predictions, all_probabilities)
    """
    
    print("\n" + "=" * 60)
    print("GENERATING PREDICTIONS")
    print("=" * 60)
    
    all_labels = []
    all_predictions = []
    all_probabilities = []
    
    # Disable gradient computation
    with torch.no_grad():
        
        for images, labels in test_loader:
            
            # Move to device
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            # Get model outputs
            outputs = model(images)
            
            # Convert to probabilities using softmax
            probabilities = F.softmax(outputs, dim=1)
            
            # Get predicted classes
            _, predicted = torch.max(outputs, dim=1)
            
            # Store results
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    print(f"\nGenerated predictions for {len(all_labels)} images")
    
    return np.array(all_labels), np.array(all_predictions), np.array(all_probabilities)


def calculate_accuracy(labels, predictions):
    """
    Calculate overall accuracy.
    
    Accuracy = (Number of correct predictions) / (Total predictions)
    
    Parameters:
        labels: True labels
        predictions: Predicted labels
        
    Returns:
        float: Accuracy as a percentage
    """
    
    correct = np.sum(labels == predictions)
    total = len(labels)
    accuracy = 100.0 * correct / total
    
    print("\n" + "=" * 60)
    print("OVERALL ACCURACY")
    print("=" * 60)
    print(f"\nCorrect predictions: {correct:,}")
    print(f"Total predictions: {total:,}")
    print(f"Accuracy: {accuracy:.2f}%")
    
    return accuracy


# =============================================================================
# CONFUSION MATRIX
# =============================================================================

def plot_confusion_matrix(labels, predictions):
    """
    Create and display a confusion matrix.
    
    WHAT IS A CONFUSION MATRIX?
    A confusion matrix shows how the model's predictions compare to the true labels.
    - Rows: True labels (what the digit actually is)
    - Columns: Predicted labels (what the model thinks it is)
    - Diagonal: Correct predictions
    - Off-diagonal: Errors (confusions between classes)
    
    Parameters:
        labels: True labels
        predictions: Predicted labels
    """
    
    print("\n" + "=" * 60)
    print("CONFUSION MATRIX ANALYSIS")
    print("=" * 60)
    
    # Calculate confusion matrix
    cm = confusion_matrix(labels, predictions)
    
    # Create figure
    plt.figure(figsize=(12, 10))
    
    # Create heatmap
    sns.heatmap(
        cm,
        annot=True,           # Show numbers in cells
        fmt='d',              # Format as integers
        cmap='Blues',         # Color scheme
        xticklabels=range(10),
        yticklabels=range(10),
        square=True,          # Square cells
        cbar_kws={'label': 'Count'}
    )
    
    plt.title('Confusion Matrix\n(Rows: True Labels, Columns: Predicted Labels)', 
              fontsize=14)
    plt.xlabel('Predicted Digit', fontsize=12)
    plt.ylabel('True Digit', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nConfusion matrix saved as 'confusion_matrix.png'")
    
    # Print most common confusions
    print("\nMost Common Confusions:")
    print("-" * 40)
    
    # Find off-diagonal elements (errors)
    confusions = []
    for i in range(10):
        for j in range(10):
            if i != j and cm[i, j] > 0:
                confusions.append((i, j, cm[i, j]))
    
    # Sort by count (descending)
    confusions.sort(key=lambda x: x[2], reverse=True)
    
    # Print top 10 confusions
    for true_label, pred_label, count in confusions[:10]:
        print(f"  True {true_label} predicted as {pred_label}: {count} times")


def plot_normalized_confusion_matrix(labels, predictions):
    """
    Create a normalized confusion matrix (shows percentages).
    
    Normalization helps when classes have different sizes.
    Each row sums to 100%.
    
    Parameters:
        labels: True labels
        predictions: Predicted labels
    """
    
    # Calculate confusion matrix
    cm = confusion_matrix(labels, predictions)
    
    # Normalize by row (true labels)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # Create figure
    plt.figure(figsize=(12, 10))
    
    # Create heatmap
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.1f',            # One decimal place
        cmap='Blues',
        xticklabels=range(10),
        yticklabels=range(10),
        square=True,
        cbar_kws={'label': 'Percentage (%)'},
        vmin=0,
        vmax=100
    )
    
    plt.title('Normalized Confusion Matrix\n(Percentage of Each True Class)', 
              fontsize=14)
    plt.xlabel('Predicted Digit', fontsize=12)
    plt.ylabel('True Digit', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('confusion_matrix_normalized.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nNormalized confusion matrix saved as 'confusion_matrix_normalized.png'")


# =============================================================================
# PER-CLASS METRICS
# =============================================================================

def print_classification_report(labels, predictions):
    """
    Print detailed per-class metrics.
    
    METRICS EXPLAINED:
    
    - Precision: Of all predictions for a class, how many were correct?
      Precision = TP / (TP + FP)
      High precision = Few false positives
    
    - Recall: Of all actual instances of a class, how many were found?
      Recall = TP / (TP + FN)
      High recall = Few false negatives
    
    - F1-Score: Harmonic mean of precision and recall
      F1 = 2 * (Precision * Recall) / (Precision + Recall)
      Balanced metric when classes are imbalanced
    
    - Support: Number of true instances for each class
    
    Parameters:
        labels: True labels
        predictions: Predicted labels
    """
    
    print("\n" + "=" * 60)
    print("PER-CLASS METRICS")
    print("=" * 60)
    
    # Generate classification report
    report = classification_report(
        labels, 
        predictions, 
        target_names=[f'Digit {i}' for i in range(10)],
        digits=4
    )
    
    print(report)


# =============================================================================
# VISUALIZE PREDICTIONS
# =============================================================================

def denormalize_image(image_tensor):
    """
    Convert normalized image back to displayable format.
    """
    image = image_tensor.numpy()
    image = (image * MNIST_STD) + MNIST_MEAN
    return np.clip(image, 0, 1)


def visualize_correct_predictions(model, test_dataset, num_samples=25):
    """
    Display a grid of correctly classified images.
    
    Parameters:
        model: The trained CNN model
        test_dataset: The test dataset
        num_samples: Number of samples to display
    """
    
    print("\n" + "=" * 60)
    print("VISUALIZING CORRECT PREDICTIONS")
    print("=" * 60)
    
    # Find correct predictions
    correct_indices = []
    
    model.eval()
    with torch.no_grad():
        for idx in range(len(test_dataset)):
            image, label = test_dataset[idx]
            image_tensor = image.unsqueeze(0).to(DEVICE)
            output = model(image_tensor)
            _, predicted = torch.max(output, 1)
            
            if predicted.item() == label:
                correct_indices.append(idx)
                
            if len(correct_indices) >= num_samples:
                break
    
    # Create grid
    grid_size = int(np.sqrt(num_samples))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    
    for i, idx in enumerate(correct_indices[:num_samples]):
        row = i // grid_size
        col = i % grid_size
        
        image, label = test_dataset[idx]
        image_display = denormalize_image(image)
        
        ax = axes[row, col]
        ax.imshow(image_display.squeeze(), cmap='gray')
        ax.set_title(f'True: {label}', fontsize=10, color='green')
        ax.axis('off')
    
    plt.suptitle('Correctly Classified Images', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('correct_predictions.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nDisplayed {num_samples} correctly classified images")
    print("Saved as 'correct_predictions.png'")


def visualize_incorrect_predictions(model, test_dataset, num_samples=25):
    """
    Display a grid of incorrectly classified images.
    
    This is very useful for understanding model weaknesses.
    
    Parameters:
        model: The trained CNN model
        test_dataset: The test dataset
        num_samples: Number of samples to display
    """
    
    print("\n" + "=" * 60)
    print("VISUALIZING INCORRECT PREDICTIONS")
    print("=" * 60)
    
    # Find incorrect predictions
    incorrect_data = []  # (index, true_label, predicted_label)
    
    model.eval()
    with torch.no_grad():
        for idx in range(len(test_dataset)):
            image, label = test_dataset[idx]
            image_tensor = image.unsqueeze(0).to(DEVICE)
            output = model(image_tensor)
            _, predicted = torch.max(output, 1)
            
            if predicted.item() != label:
                incorrect_data.append((idx, label, predicted.item()))
                
            if len(incorrect_data) >= num_samples:
                break
    
    if len(incorrect_data) == 0:
        print("No incorrect predictions found!")
        return
    
    # Create grid
    num_to_show = min(num_samples, len(incorrect_data))
    grid_size = int(np.ceil(np.sqrt(num_to_show)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(14, 14))
    
    for i in range(grid_size * grid_size):
        row = i // grid_size
        col = i % grid_size
        ax = axes[row, col]
        
        if i < num_to_show:
            idx, true_label, pred_label = incorrect_data[i]
            image, _ = test_dataset[idx]
            image_display = denormalize_image(image)
            
            ax.imshow(image_display.squeeze(), cmap='gray')
            ax.set_title(f'True: {true_label}, Pred: {pred_label}', 
                        fontsize=10, color='red')
        ax.axis('off')
    
    plt.suptitle('Incorrectly Classified Images\n(True Label vs Predicted)', 
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('incorrect_predictions.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nDisplayed {num_to_show} incorrectly classified images")
    print("Saved as 'incorrect_predictions.png'")
    
    # Analyze errors
    print("\nError Analysis:")
    print("-" * 40)
    
    # Count confusion pairs
    confusion_counts = {}
    for _, true_label, pred_label in incorrect_data:
        key = (true_label, pred_label)
        confusion_counts[key] = confusion_counts.get(key, 0) + 1
    
    # Sort by frequency
    sorted_confusions = sorted(confusion_counts.items(), 
                               key=lambda x: x[1], reverse=True)
    
    print("Most common errors in this sample:")
    for (true_label, pred_label), count in sorted_confusions[:5]:
        print(f"  True {true_label} → Predicted {pred_label}: {count} times")


def visualize_predictions_with_confidence(model, test_dataset, num_samples=10):
    """
    Display predictions with confidence scores (probabilities).
    
    This shows how certain the model is about each prediction.
    
    Parameters:
        model: The trained CNN model
        test_dataset: The test dataset
        num_samples: Number of samples to display
    """
    
    print("\n" + "=" * 60)
    print("PREDICTIONS WITH CONFIDENCE SCORES")
    print("=" * 60)
    
    fig, axes = plt.subplots(2, num_samples, figsize=(2 * num_samples, 5))
    
    model.eval()
    with torch.no_grad():
        for i in range(num_samples):
            # Get image and make prediction
            image, true_label = test_dataset[i]
            image_tensor = image.unsqueeze(0).to(DEVICE)
            output = model(image_tensor)
            probs = F.softmax(output, dim=1).cpu().numpy()[0]
            predicted = np.argmax(probs)
            
            # Top row: Image
            ax_img = axes[0, i]
            image_display = denormalize_image(image)
            ax_img.imshow(image_display.squeeze(), cmap='gray')
            
            # Color code by correctness
            color = 'green' if predicted == true_label else 'red'
            ax_img.set_title(f'True: {true_label}\nPred: {predicted}', 
                           fontsize=10, color=color)
            ax_img.axis('off')
            
            # Bottom row: Probability bar chart
            ax_bar = axes[1, i]
            bars = ax_bar.bar(range(10), probs * 100)
            
            # Color the predicted class
            bars[predicted].set_color('red' if predicted != true_label else 'green')
            
            ax_bar.set_xlabel('Digit', fontsize=8)
            ax_bar.set_ylabel('Prob %', fontsize=8)
            ax_bar.set_ylim([0, 100])
            ax_bar.set_xticks(range(10))
    
    plt.suptitle('Predictions with Confidence Scores', fontsize=14, y=1.05)
    plt.tight_layout()
    plt.savefig('predictions_with_confidence.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nSaved as 'predictions_with_confidence.png'")


# =============================================================================
# MAIN EVALUATION FUNCTION
# =============================================================================

def main():
    """
    Main function to run comprehensive model evaluation.
    """
    
    print("\n" + "=" * 60)
    print("CNN MODEL EVALUATION")
    print("=" * 60)
    print(f"\nDevice: {DEVICE}")
    
    # Load test data
    test_loader, test_dataset = load_test_data()
    
    # Load trained model
    model = load_trained_model()
    
    if model is None:
        return
    
    # Get all predictions
    labels, predictions, probabilities = get_all_predictions(model, test_loader)
    
    # Calculate overall accuracy
    accuracy = calculate_accuracy(labels, predictions)
    
    # Plot confusion matrices
    plot_confusion_matrix(labels, predictions)
    plot_normalized_confusion_matrix(labels, predictions)
    
    # Print per-class metrics
    print_classification_report(labels, predictions)
    
    # Visualize predictions
    visualize_correct_predictions(model, test_dataset, num_samples=25)
    visualize_incorrect_predictions(model, test_dataset, num_samples=25)
    visualize_predictions_with_confidence(model, test_dataset, num_samples=10)
    
    # Summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"""
    Model Evaluation Complete!
    
    Key Results:
    - Overall Test Accuracy: {accuracy:.2f}%
    - Total Test Images: {len(labels):,}
    - Correct Predictions: {np.sum(labels == predictions):,}
    - Incorrect Predictions: {np.sum(labels != predictions):,}
    
    Generated Visualizations:
    1. confusion_matrix.png - Raw confusion counts
    2. confusion_matrix_normalized.png - Percentage view
    3. correct_predictions.png - Examples of correct classifications
    4. incorrect_predictions.png - Examples of errors
    5. predictions_with_confidence.png - Confidence scores
    
    Observations:
    - The model achieves high accuracy on MNIST (typically >98%)
    - Most confusions are between visually similar digits
      (e.g., 4↔9, 3↔8, 7↔1)
    - Some handwriting styles are inherently ambiguous
    
    Next steps for improvement:
    1. Data augmentation (rotation, scaling)
    2. Deeper architecture
    3. Regularization (dropout)
    4. Learning rate scheduling
    """)


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()
