"""
04_training.py - Training the CNN on MNIST
===========================================

LEARNING OBJECTIVES:
- Understand the training loop for neural networks
- Learn about loss functions and optimizers
- See how to track training progress
- Learn to save trained models

TRAINING OVERVIEW:
Training a neural network involves:
1. Forward pass: Feed data through the network
2. Loss calculation: Measure how wrong the predictions are
3. Backward pass: Compute gradients (how to adjust weights)
4. Weight update: Adjust weights to reduce the loss
5. Repeat for many batches and epochs
"""

# =============================================================================
# IMPORTS
# =============================================================================

# PyTorch core libraries
import torch
import torch.nn as nn
import torch.optim as optim

# Data handling
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Progress bar
from tqdm import tqdm

# Plotting
import matplotlib.pyplot as plt

# File operations
import os

# Time tracking
import time

# Import our CNN model from the previous file
from cnn_model_module import ConvolutionalNeuralNetwork


# =============================================================================
# CONFIGURATION - All hyperparameters in one place
# =============================================================================

# Hyperparameters are settings that we choose before training
# They significantly affect training outcomes

# LEARNING RATE
# How big of a step to take when updating weights
# - Too high: Training becomes unstable, loss might increase
# - Too low: Training is very slow, might get stuck
# - Good starting point for Adam optimizer: 0.001
LEARNING_RATE = 0.001

# BATCH SIZE
# Number of images processed together before updating weights
# - Larger: Faster training, but requires more memory
# - Smaller: More frequent updates, but noisier gradients
BATCH_SIZE = 64

# NUMBER OF EPOCHS
# One epoch = one complete pass through the training data
# - More epochs: Model sees data more times, can learn more
# - Too many: Risk of overfitting (memorizing training data)
NUMBER_OF_EPOCHS = 5

# DATA DIRECTORY
DATA_DIRECTORY = './mnist_data'

# MODEL SAVE DIRECTORY
MODEL_SAVE_DIRECTORY = './saved_models'

# DEVICE SELECTION
# Use GPU if available, otherwise CPU
# GPU training is much faster for neural networks
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# =============================================================================
# DATA LOADING
# =============================================================================

def prepare_data_loaders():
    """
    Prepare the training and test data loaders.
    
    This function:
    1. Defines the data transformations
    2. Loads the MNIST datasets
    3. Creates DataLoaders for batch processing
    
    Returns:
        tuple: (training_loader, test_loader)
    """
    
    print("=" * 60)
    print("PREPARING DATA")
    print("=" * 60)
    
    # Define transformations
    # Same as in 01_data_loader.py
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # Load training dataset
    training_dataset = datasets.MNIST(
        root=DATA_DIRECTORY,
        train=True,
        download=True,
        transform=transform
    )
    
    # Load test dataset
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
    
    print(f"\nTraining set: {len(training_dataset)} images")
    print(f"Test set: {len(test_dataset)} images")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Training batches per epoch: {len(training_loader)}")
    
    return training_loader, test_loader


# =============================================================================
# MODEL SETUP
# =============================================================================

def setup_model():
    """
    Create the model, loss function, and optimizer.
    
    Returns:
        tuple: (model, loss_function, optimizer)
    """
    
    print("\n" + "=" * 60)
    print("SETTING UP MODEL")
    print("=" * 60)
    
    # -------------------------------------------------------------------------
    # CREATE THE MODEL
    # -------------------------------------------------------------------------
    
    # Instantiate our CNN
    model = ConvolutionalNeuralNetwork()
    
    # Move model to the selected device (GPU or CPU)
    model = model.to(DEVICE)
    
    print(f"\nModel created and moved to: {DEVICE}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")
    
    # -------------------------------------------------------------------------
    # LOSS FUNCTION
    # -------------------------------------------------------------------------
    #
    # CrossEntropyLoss is the standard choice for multi-class classification
    # It combines:
    # 1. Softmax: Converts raw scores to probabilities
    # 2. Negative Log Likelihood: Measures how wrong the predictions are
    #
    # Why CrossEntropyLoss?
    # - Works well with softmax outputs
    # - Penalizes confident wrong predictions heavily
    # - Standard for classification tasks
    #
    loss_function = nn.CrossEntropyLoss()
    
    print(f"\nLoss function: CrossEntropyLoss")
    print("  - Combines softmax and negative log likelihood")
    print("  - Perfect for multi-class classification")
    
    # -------------------------------------------------------------------------
    # OPTIMIZER
    # -------------------------------------------------------------------------
    #
    # Adam (Adaptive Moment Estimation) optimizer
    # Combines the best of:
    # - Momentum: Uses moving average of gradients
    # - RMSprop: Adapts learning rate per parameter
    #
    # Why Adam?
    # - Works well out of the box
    # - Adapts learning rate automatically
    # - Widely used and well-tested
    #
    optimizer = optim.Adam(
        params=model.parameters(),  # What to optimize
        lr=LEARNING_RATE            # Initial learning rate
    )
    
    print(f"\nOptimizer: Adam")
    print(f"  - Learning rate: {LEARNING_RATE}")
    print("  - Automatically adapts learning rate per parameter")
    
    return model, loss_function, optimizer


# =============================================================================
# TRAINING LOOP
# =============================================================================

def train_one_epoch(model, training_loader, loss_function, optimizer, epoch_number):
    """
    Train the model for one epoch.
    
    One epoch = one complete pass through the training data.
    
    Parameters:
        model: The CNN model
        training_loader: DataLoader for training data
        loss_function: The loss function (CrossEntropyLoss)
        optimizer: The optimizer (Adam)
        epoch_number: Current epoch number (for display)
        
    Returns:
        tuple: (average_loss, accuracy)
    """
    
    # Set model to training mode
    # This enables dropout, batch normalization in training mode, etc.
    model.train()
    
    # Variables to track progress
    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    # Create progress bar
    progress_bar = tqdm(
        training_loader,
        desc=f"Epoch {epoch_number + 1}/{NUMBER_OF_EPOCHS}",
        unit="batch"
    )
    
    # Iterate through batches
    for batch_index, (images, labels) in enumerate(progress_bar):
        
        # ---------------------------------------------------------------------
        # STEP 1: Move data to device (GPU or CPU)
        # ---------------------------------------------------------------------
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        
        # ---------------------------------------------------------------------
        # STEP 2: Zero the gradients
        # ---------------------------------------------------------------------
        # PyTorch accumulates gradients by default
        # We need to zero them before each batch
        # Otherwise, gradients from previous batches would add up
        optimizer.zero_grad()
        
        # ---------------------------------------------------------------------
        # STEP 3: Forward pass
        # ---------------------------------------------------------------------
        # Pass images through the network to get predictions
        # Output shape: [batch_size, 10] (scores for each class)
        outputs = model(images)
        
        # ---------------------------------------------------------------------
        # STEP 4: Calculate loss
        # ---------------------------------------------------------------------
        # Compare predictions to actual labels
        # CrossEntropyLoss expects:
        #   - outputs: [batch_size, num_classes] (raw scores)
        #   - labels: [batch_size] (class indices)
        loss = loss_function(outputs, labels)
        
        # ---------------------------------------------------------------------
        # STEP 5: Backward pass (Backpropagation)
        # ---------------------------------------------------------------------
        # Compute gradients of the loss with respect to all parameters
        # This is where the "learning" happens!
        loss.backward()
        
        # ---------------------------------------------------------------------
        # STEP 6: Update weights
        # ---------------------------------------------------------------------
        # Use the optimizer to update model parameters based on gradients
        # Parameters = Parameters - learning_rate * gradients (simplified)
        optimizer.step()
        
        # ---------------------------------------------------------------------
        # STEP 7: Track metrics
        # ---------------------------------------------------------------------
        
        # Add batch loss to total
        total_loss += loss.item()
        
        # Count correct predictions
        # torch.max returns (values, indices), we want indices
        _, predicted_classes = torch.max(outputs, dim=1)
        correct_predictions += (predicted_classes == labels).sum().item()
        total_samples += labels.size(0)
        
        # Update progress bar
        current_accuracy = 100.0 * correct_predictions / total_samples
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{current_accuracy:.2f}%'
        })
    
    # Calculate epoch averages
    average_loss = total_loss / len(training_loader)
    accuracy = 100.0 * correct_predictions / total_samples
    
    return average_loss, accuracy


# =============================================================================
# VALIDATION/TESTING
# =============================================================================

def evaluate_model(model, test_loader, loss_function):
    """
    Evaluate the model on the test set.
    
    IMPORTANT: We don't train on test data!
    This gives us an unbiased estimate of model performance.
    
    Parameters:
        model: The CNN model
        test_loader: DataLoader for test data
        loss_function: The loss function
        
    Returns:
        tuple: (average_loss, accuracy)
    """
    
    # Set model to evaluation mode
    # This disables dropout, uses running stats for batch norm, etc.
    model.eval()
    
    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    # Disable gradient computation for evaluation
    # This speeds up computation and reduces memory usage
    with torch.no_grad():
        
        for images, labels in test_loader:
            
            # Move data to device
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            
            # Forward pass only (no backward pass needed)
            outputs = model(images)
            
            # Calculate loss
            loss = loss_function(outputs, labels)
            total_loss += loss.item()
            
            # Count correct predictions
            _, predicted_classes = torch.max(outputs, dim=1)
            correct_predictions += (predicted_classes == labels).sum().item()
            total_samples += labels.size(0)
    
    # Calculate averages
    average_loss = total_loss / len(test_loader)
    accuracy = 100.0 * correct_predictions / total_samples
    
    return average_loss, accuracy


# =============================================================================
# TRAINING HISTORY
# =============================================================================

def plot_training_history(history):
    """
    Plot the training and validation metrics over epochs.
    
    Parameters:
        history: Dictionary containing training history
    """
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Loss
    ax1 = axes[0]
    ax1.plot(epochs, history['train_loss'], 'b-o', label='Training Loss')
    ax1.plot(epochs, history['test_loss'], 'r-o', label='Test Loss')
    ax1.set_title('Loss Over Epochs', fontsize=14)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Accuracy
    ax2 = axes[1]
    ax2.plot(epochs, history['train_accuracy'], 'b-o', label='Training Accuracy')
    ax2.plot(epochs, history['test_accuracy'], 'r-o', label='Test Accuracy')
    ax2.set_title('Accuracy Over Epochs', fontsize=14)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([90, 100])  # Focus on high accuracy range
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nTraining history plot saved as 'training_history.png'")


# =============================================================================
# SAVE MODEL
# =============================================================================

def save_model(model, filename='cnn_mnist_model.pth'):
    """
    Save the trained model to disk.
    
    Why save models?
    - Training takes time, we don't want to repeat it
    - Can load the model later for predictions
    - Can share the model with others
    
    Parameters:
        model: The trained CNN model
        filename: Name of the file to save to
    """
    
    # Create save directory if it doesn't exist
    os.makedirs(MODEL_SAVE_DIRECTORY, exist_ok=True)
    
    # Full path to save file
    save_path = os.path.join(MODEL_SAVE_DIRECTORY, filename)
    
    # Save the model's state dictionary
    # This contains all the learned weights and biases
    torch.save(model.state_dict(), save_path)
    
    print(f"\nModel saved to: {save_path}")


def load_model(filename='cnn_mnist_model.pth'):
    """
    Load a trained model from disk.
    
    Parameters:
        filename: Name of the file to load from
        
    Returns:
        model: The loaded CNN model
    """
    
    # Full path to load file
    load_path = os.path.join(MODEL_SAVE_DIRECTORY, filename)
    
    # Create a new model instance
    model = ConvolutionalNeuralNetwork()
    
    # Load the saved weights
    model.load_state_dict(torch.load(load_path, weights_only=True))
    
    # Move to device
    model = model.to(DEVICE)
    
    print(f"\nModel loaded from: {load_path}")
    
    return model


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================

def train_model():
    """
    Main function to train the CNN.
    
    This function orchestrates the entire training process:
    1. Prepare data
    2. Set up model
    3. Train for multiple epochs
    4. Track and plot progress
    5. Save the final model
    """
    
    print("\n" + "=" * 60)
    print("CNN TRAINING ON MNIST")
    print("=" * 60)
    print(f"\nDevice: {DEVICE}")
    print(f"PyTorch version: {torch.__version__}")
    
    # -------------------------------------------------------------------------
    # STEP 1: Prepare data
    # -------------------------------------------------------------------------
    training_loader, test_loader = prepare_data_loaders()
    
    # -------------------------------------------------------------------------
    # STEP 2: Set up model, loss, optimizer
    # -------------------------------------------------------------------------
    model, loss_function, optimizer = setup_model()
    
    # -------------------------------------------------------------------------
    # STEP 3: Training loop
    # -------------------------------------------------------------------------
    
    print("\n" + "=" * 60)
    print("TRAINING")
    print("=" * 60)
    print(f"\nHyperparameters:")
    print(f"  - Learning rate: {LEARNING_RATE}")
    print(f"  - Batch size: {BATCH_SIZE}")
    print(f"  - Number of epochs: {NUMBER_OF_EPOCHS}")
    print("\nStarting training...\n")
    
    # Dictionary to store training history
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'test_loss': [],
        'test_accuracy': []
    }
    
    # Track training time
    start_time = time.time()
    
    # Train for specified number of epochs
    for epoch in range(NUMBER_OF_EPOCHS):
        
        # Train for one epoch
        train_loss, train_accuracy = train_one_epoch(
            model=model,
            training_loader=training_loader,
            loss_function=loss_function,
            optimizer=optimizer,
            epoch_number=epoch
        )
        
        # Evaluate on test set
        test_loss, test_accuracy = evaluate_model(
            model=model,
            test_loader=test_loader,
            loss_function=loss_function
        )
        
        # Store metrics
        history['train_loss'].append(train_loss)
        history['train_accuracy'].append(train_accuracy)
        history['test_loss'].append(test_loss)
        history['test_accuracy'].append(test_accuracy)
        
        # Print epoch summary
        print(f"\nEpoch {epoch + 1}/{NUMBER_OF_EPOCHS} Summary:")
        print(f"  Training   - Loss: {train_loss:.4f}, Accuracy: {train_accuracy:.2f}%")
        print(f"  Validation - Loss: {test_loss:.4f}, Accuracy: {test_accuracy:.2f}%")
        print()
    
    # Calculate total training time
    total_time = time.time() - start_time
    
    # -------------------------------------------------------------------------
    # STEP 4: Final results
    # -------------------------------------------------------------------------
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"\nTotal training time: {total_time:.2f} seconds")
    print(f"Time per epoch: {total_time / NUMBER_OF_EPOCHS:.2f} seconds")
    print(f"\nFinal test accuracy: {history['test_accuracy'][-1]:.2f}%")
    
    # -------------------------------------------------------------------------
    # STEP 5: Plot training history
    # -------------------------------------------------------------------------
    plot_training_history(history)
    
    # -------------------------------------------------------------------------
    # STEP 6: Save the model
    # -------------------------------------------------------------------------
    save_model(model)
    
    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"""
    Training completed successfully!
    
    Results:
    - Final training accuracy: {history['train_accuracy'][-1]:.2f}%
    - Final test accuracy: {history['test_accuracy'][-1]:.2f}%
    - Model saved to: {MODEL_SAVE_DIRECTORY}/cnn_mnist_model.pth
    
    Key observations:
    - Training accuracy ≈ test accuracy: Good! Model generalizes well.
    - High accuracy achieved quickly: MNIST is a well-structured dataset.
    - No significant overfitting: Loss curves are similar.
    
    Next step: Run 05_evaluation.py for detailed evaluation!
    """)
    
    return model, history


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    # This code runs when you execute: python 04_training.py
    trained_model, training_history = train_model()
