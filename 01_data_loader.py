"""
01_data_loader.py - Loading and Understanding the MNIST Dataset
================================================================

LEARNING OBJECTIVES:
- Understand how to load standard datasets in PyTorch
- Explore the structure of the MNIST dataset
- Understand data transformations and normalization
- Learn about DataLoaders for batch processing

WHAT IS MNIST?
MNIST (Modified National Institute of Standards and Technology) is a dataset
of 70,000 handwritten digits (0-9). Each image is 28x28 pixels in grayscale.
- Training set: 60,000 images
- Test set: 10,000 images

This is the "Hello World" of machine learning - a standard benchmark that
allows us to focus on learning the model architecture rather than data preprocessing.
"""

# =============================================================================
# IMPORTS
# =============================================================================

# PyTorch: The main deep learning framework
import torch

# Torchvision: Provides common datasets and image transformations
from torchvision import datasets, transforms

# DataLoader: Helps us iterate through the data in batches
from torch.utils.data import DataLoader

# OS: For file path operations
import os


# =============================================================================
# CONFIGURATION - All settings in one place for easy modification
# =============================================================================

# Where to save/load the MNIST data
# The dataset will be downloaded here if not already present
DATA_DIRECTORY = './mnist_data'

# Batch size: How many images to process at once during training
# - Smaller batch = more frequent updates, but noisier gradients
# - Larger batch = smoother gradients, but requires more memory
# - 64 is a common starting point for MNIST
BATCH_SIZE = 64

# Whether to shuffle the training data
# Shuffling helps prevent the model from learning the order of examples
SHUFFLE_TRAINING_DATA = True

# Number of worker processes for data loading
# More workers = faster data loading, but uses more CPU resources
# Set to 0 for Windows compatibility
NUMBER_OF_WORKERS = 0


# =============================================================================
# DATA TRANSFORMATIONS
# =============================================================================

def create_data_transforms():
    """
    Create the transformation pipeline for MNIST images.
    
    WHAT ARE TRANSFORMS?
    Transforms are operations applied to each image before it's fed to the model.
    They can include:
    - Converting to tensor (required for PyTorch)
    - Normalizing pixel values
    - Data augmentation (rotation, flipping, etc.)
    
    For this basic example, we apply two transforms:
    1. ToTensor(): Converts PIL Image (0-255) to PyTorch Tensor (0.0-1.0)
    2. Normalize(): Standardizes the data using mean and standard deviation
    
    WHY NORMALIZE?
    - Neural networks train better when input values are small and centered
    - The MNIST dataset has mean≈0.1307 and std≈0.3081 for pixel values
    - After normalization: (pixel - mean) / std, values are centered around 0
    
    Returns:
        torchvision.transforms.Compose: A composition of transforms
    """
    
    # Define the mean and standard deviation of the MNIST dataset
    # These values are precomputed from the training set
    MNIST_MEAN = (0.1307,)  # Tuple with single value for grayscale
    MNIST_STD = (0.3081,)   # Tuple with single value for grayscale
    
    # Create a composition of transforms
    # Compose chains multiple transforms together
    transform_pipeline = transforms.Compose([
        
        # TRANSFORM 1: Convert to Tensor
        # --------------------------------
        # Input: PIL Image with values 0-255
        # Output: PyTorch Tensor with values 0.0-1.0
        # Also changes shape from (H, W) to (C, H, W) where C=1 for grayscale
        transforms.ToTensor(),
        
        # TRANSFORM 2: Normalize
        # --------------------------------
        # Input: Tensor with values 0.0-1.0
        # Output: Tensor with values centered around 0
        # Formula: output = (input - mean) / std
        # This makes training more stable and faster
        transforms.Normalize(mean=MNIST_MEAN, std=MNIST_STD)
    ])
    
    return transform_pipeline


# =============================================================================
# LOADING THE DATASETS
# =============================================================================

def load_mnist_training_data(transform):
    """
    Load the MNIST training dataset.
    
    The training set contains 60,000 images that we use to train our model.
    The model will see these images multiple times during training.
    
    Parameters:
        transform: The transformation pipeline to apply to each image
        
    Returns:
        torchvision.datasets.MNIST: The training dataset
    """
    
    print("=" * 60)
    print("LOADING MNIST TRAINING DATA")
    print("=" * 60)
    
    # Load the training dataset
    training_dataset = datasets.MNIST(
        root=DATA_DIRECTORY,      # Where to store the data
        train=True,               # Get the training set (not test set)
        download=True,            # Download if not already present
        transform=transform       # Apply our transforms to each image
    )
    
    # Print information about the dataset
    print(f"\nTraining dataset loaded successfully!")
    print(f"Number of training images: {len(training_dataset)}")
    print(f"Image shape: {training_dataset[0][0].shape}")
    print(f"  - 1 = number of color channels (grayscale)")
    print(f"  - 28 = image height in pixels")
    print(f"  - 28 = image width in pixels")
    
    return training_dataset


def load_mnist_test_data(transform):
    """
    Load the MNIST test dataset.
    
    The test set contains 10,000 images that we use to evaluate our model.
    IMPORTANT: We never train on test data! It's only for final evaluation.
    This gives us an unbiased estimate of how well our model generalizes.
    
    Parameters:
        transform: The transformation pipeline to apply to each image
        
    Returns:
        torchvision.datasets.MNIST: The test dataset
    """
    
    print("\n" + "=" * 60)
    print("LOADING MNIST TEST DATA")
    print("=" * 60)
    
    # Load the test dataset
    test_dataset = datasets.MNIST(
        root=DATA_DIRECTORY,      # Where to store the data
        train=False,              # Get the test set (not training set)
        download=True,            # Download if not already present
        transform=transform       # Apply our transforms to each image
    )
    
    # Print information about the dataset
    print(f"\nTest dataset loaded successfully!")
    print(f"Number of test images: {len(test_dataset)}")
    
    return test_dataset


# =============================================================================
# CREATING DATA LOADERS
# =============================================================================

def create_data_loaders(training_dataset, test_dataset):
    """
    Create DataLoaders for batch processing.
    
    WHAT IS A DATALOADER?
    A DataLoader wraps a dataset and provides:
    - Automatic batching (grouping images together)
    - Shuffling (randomizing order for training)
    - Parallel data loading (using multiple CPU workers)
    - Easy iteration in training loops
    
    WHY USE BATCHES?
    - Processing one image at a time is slow
    - Processing all images at once requires too much memory
    - Batches balance speed and memory usage
    - Batch gradients are smoother than single-image gradients
    
    Parameters:
        training_dataset: The MNIST training dataset
        test_dataset: The MNIST test dataset
        
    Returns:
        tuple: (training_loader, test_loader)
    """
    
    print("\n" + "=" * 60)
    print("CREATING DATA LOADERS")
    print("=" * 60)
    
    # Create the training data loader
    training_loader = DataLoader(
        dataset=training_dataset,           # The dataset to load from
        batch_size=BATCH_SIZE,              # Number of images per batch
        shuffle=SHUFFLE_TRAINING_DATA,      # Randomize order each epoch
        num_workers=NUMBER_OF_WORKERS       # Parallel loading processes
    )
    
    # Create the test data loader
    # Note: We don't shuffle test data - order doesn't matter for evaluation
    test_loader = DataLoader(
        dataset=test_dataset,               # The dataset to load from
        batch_size=BATCH_SIZE,              # Number of images per batch
        shuffle=False,                      # No need to shuffle test data
        num_workers=NUMBER_OF_WORKERS       # Parallel loading processes
    )
    
    # Calculate and print batch information
    num_training_batches = len(training_loader)
    num_test_batches = len(test_loader)
    
    print(f"\nData loaders created successfully!")
    print(f"\nTraining loader:")
    print(f"  - Batch size: {BATCH_SIZE}")
    print(f"  - Number of batches: {num_training_batches}")
    print(f"  - Total images: {num_training_batches * BATCH_SIZE} (approx)")
    print(f"  - Shuffle: {SHUFFLE_TRAINING_DATA}")
    
    print(f"\nTest loader:")
    print(f"  - Batch size: {BATCH_SIZE}")
    print(f"  - Number of batches: {num_test_batches}")
    print(f"  - Total images: {len(test_dataset)}")
    print(f"  - Shuffle: False")
    
    return training_loader, test_loader


# =============================================================================
# EXPLORING A BATCH
# =============================================================================

def explore_batch(data_loader, dataset_name="Dataset"):
    """
    Explore the first batch from a data loader.
    
    This function helps us understand the structure of our data:
    - Shape of image tensors
    - Shape of label tensors
    - Range of values
    
    Parameters:
        data_loader: A PyTorch DataLoader
        dataset_name: Name for display purposes
    """
    
    print("\n" + "=" * 60)
    print(f"EXPLORING A BATCH FROM {dataset_name.upper()}")
    print("=" * 60)
    
    # Get one batch of data
    # iter() creates an iterator, next() gets the first item
    images, labels = next(iter(data_loader))
    
    print(f"\nBatch contents:")
    print(f"  - Images tensor shape: {images.shape}")
    print(f"    → {images.shape[0]} images in this batch")
    print(f"    → {images.shape[1]} color channel (grayscale)")
    print(f"    → {images.shape[2]}x{images.shape[3]} pixels")
    
    print(f"\n  - Labels tensor shape: {labels.shape}")
    print(f"    → {labels.shape[0]} labels (one per image)")
    
    print(f"\n  - Image value range: [{images.min():.4f}, {images.max():.4f}]")
    print(f"    (Normalized around 0)")
    
    print(f"\n  - Labels in this batch: {labels.tolist()[:10]}...")
    print(f"    (Showing first 10 labels)")
    
    print(f"\n  - Data type of images: {images.dtype}")
    print(f"  - Data type of labels: {labels.dtype}")
    
    return images, labels


# =============================================================================
# MAIN FUNCTION - Run this file to see the data loading in action
# =============================================================================

def main():
    """
    Main function to demonstrate data loading.
    
    This function:
    1. Creates the transformation pipeline
    2. Loads training and test datasets
    3. Creates data loaders
    4. Explores a batch of data
    """
    
    print("\n" + "=" * 60)
    print("MNIST DATA LOADING DEMONSTRATION")
    print("=" * 60)
    print("\nThis script demonstrates how to load and prepare the MNIST")
    print("dataset for training a Convolutional Neural Network (CNN).")
    
    # Step 1: Create transforms
    print("\n\n>>> STEP 1: Creating data transforms...")
    transform = create_data_transforms()
    print("Transforms created: ToTensor → Normalize")
    
    # Step 2: Load datasets
    print("\n\n>>> STEP 2: Loading datasets...")
    training_dataset = load_mnist_training_data(transform)
    test_dataset = load_mnist_test_data(transform)
    
    # Step 3: Create data loaders
    print("\n\n>>> STEP 3: Creating data loaders...")
    training_loader, test_loader = create_data_loaders(
        training_dataset, 
        test_dataset
    )
    
    # Step 4: Explore a batch
    print("\n\n>>> STEP 4: Exploring a batch of training data...")
    sample_images, sample_labels = explore_batch(
        training_loader, 
        "Training Set"
    )
    
    # Summary
    print("\n\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("\nData loading complete! Key takeaways:")
    print("1. MNIST has 60,000 training images and 10,000 test images")
    print("2. Each image is 28x28 pixels, grayscale (1 channel)")
    print("3. Labels are integers from 0 to 9")
    print("4. Data is normalized to have mean≈0 and std≈1")
    print("5. DataLoaders provide batches of 64 images for efficient processing")
    print("\nNext step: Run 02_visualize_data.py to see the images!")
    
    return training_loader, test_loader


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    # This code runs when you execute: python 01_data_loader.py
    training_loader, test_loader = main()
