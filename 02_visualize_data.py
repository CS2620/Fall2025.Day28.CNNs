"""
02_visualize_data.py - Visualizing the MNIST Dataset
=====================================================

LEARNING OBJECTIVES:
- Understand how images are represented as numerical arrays
- Visualize sample images from each digit class
- See how normalization affects pixel values
- Get intuition for what the CNN will learn

WHY VISUALIZE DATA?
Before training any machine learning model, it's crucial to:
1. Verify the data loaded correctly
2. Understand what the model will see
3. Identify any potential issues (corrupted images, class imbalance, etc.)
4. Build intuition about the task difficulty
"""

# =============================================================================
# IMPORTS
# =============================================================================

# PyTorch for tensor operations
import torch

# Torchvision for datasets and transforms
from torchvision import datasets, transforms

# Matplotlib for plotting
import matplotlib.pyplot as plt

# NumPy for numerical operations
import numpy as np


# =============================================================================
# CONFIGURATION
# =============================================================================

# Directory where MNIST data is stored
DATA_DIRECTORY = './mnist_data'

# MNIST normalization values (same as in data_loader.py)
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

# Number of sample images to show per digit
SAMPLES_PER_DIGIT = 5


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def denormalize_image(normalized_image):
    """
    Convert a normalized image back to original pixel values (0-1 range).
    
    During data loading, we normalize images using:
        normalized = (original - mean) / std
    
    To reverse this (for visualization):
        original = (normalized * std) + mean
    
    Parameters:
        normalized_image: Tensor with normalized pixel values
        
    Returns:
        numpy.ndarray: Image with pixel values in 0-1 range
    """
    
    # Convert tensor to numpy array
    image_numpy = normalized_image.numpy()
    
    # Reverse the normalization
    denormalized = (image_numpy * MNIST_STD) + MNIST_MEAN
    
    # Clip values to ensure they're in valid range [0, 1]
    denormalized = np.clip(denormalized, 0, 1)
    
    return denormalized


def load_mnist_for_visualization():
    """
    Load the MNIST dataset for visualization purposes.
    
    Returns:
        tuple: (training_dataset, test_dataset)
    """
    
    print("=" * 60)
    print("LOADING MNIST DATA FOR VISUALIZATION")
    print("=" * 60)
    
    # Define transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))
    ])
    
    # Load training data
    training_dataset = datasets.MNIST(
        root=DATA_DIRECTORY,
        train=True,
        download=True,
        transform=transform
    )
    
    print(f"\nLoaded {len(training_dataset)} training images")
    
    return training_dataset


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def visualize_single_image(dataset, index=0):
    """
    Visualize a single image from the dataset with detailed information.
    
    This function shows:
    - The image itself
    - Its label
    - Pixel value statistics
    - Raw numerical data for a portion of the image
    
    Parameters:
        dataset: The MNIST dataset
        index: Index of the image to visualize
    """
    
    print("\n" + "=" * 60)
    print(f"VISUALIZING SINGLE IMAGE (Index: {index})")
    print("=" * 60)
    
    # Get the image and label
    # Dataset returns (image_tensor, label)
    image_tensor, label = dataset[index]
    
    print(f"\n1. IMAGE INFORMATION:")
    print(f"   - Label (digit): {label}")
    print(f"   - Tensor shape: {image_tensor.shape}")
    print(f"   - Data type: {image_tensor.dtype}")
    
    print(f"\n2. NORMALIZED PIXEL VALUES:")
    print(f"   - Minimum: {image_tensor.min():.4f}")
    print(f"   - Maximum: {image_tensor.max():.4f}")
    print(f"   - Mean: {image_tensor.mean():.4f}")
    
    # Denormalize for visualization
    image_denorm = denormalize_image(image_tensor)
    
    print(f"\n3. DENORMALIZED PIXEL VALUES (0-1 range):")
    print(f"   - Minimum: {image_denorm.min():.4f}")
    print(f"   - Maximum: {image_denorm.max():.4f}")
    
    # Show a small portion of the raw data
    print(f"\n4. RAW PIXEL DATA (center 5x5 region):")
    center_region = image_denorm[0, 11:16, 11:16]  # [channel, height, width]
    print("   Values (0=black, 1=white):")
    for row in center_region:
        formatted_row = ' '.join([f'{val:.2f}' for val in row])
        print(f"   [{formatted_row}]")
    
    # Create the visualization
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    # Left: Normalized image (what the CNN sees)
    ax1 = axes[0]
    im1 = ax1.imshow(image_tensor.squeeze(), cmap='gray')
    ax1.set_title(f'Normalized Image\n(Label: {label})', fontsize=12)
    ax1.set_xlabel('Pixel Column')
    ax1.set_ylabel('Pixel Row')
    plt.colorbar(im1, ax=ax1, label='Normalized Value')
    
    # Right: Denormalized image (original appearance)
    ax2 = axes[1]
    im2 = ax2.imshow(image_denorm.squeeze(), cmap='gray', vmin=0, vmax=1)
    ax2.set_title(f'Denormalized Image\n(Label: {label})', fontsize=12)
    ax2.set_xlabel('Pixel Column')
    ax2.set_ylabel('Pixel Row')
    plt.colorbar(im2, ax=ax2, label='Pixel Intensity (0-1)')
    
    plt.tight_layout()
    plt.savefig('single_image_visualization.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\n   Figure saved as 'single_image_visualization.png'")


def visualize_samples_grid(dataset, num_samples=25):
    """
    Display a grid of sample images from the dataset.
    
    This gives an overview of the variety in the data.
    
    Parameters:
        dataset: The MNIST dataset
        num_samples: Number of images to display (should be a perfect square)
    """
    
    print("\n" + "=" * 60)
    print(f"VISUALIZING {num_samples} SAMPLE IMAGES")
    print("=" * 60)
    
    # Calculate grid dimensions
    grid_size = int(np.sqrt(num_samples))
    
    # Create figure
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    
    # Flatten axes for easy iteration
    axes_flat = axes.flatten()
    
    # Plot each image
    for idx in range(num_samples):
        # Get image and label
        image_tensor, label = dataset[idx]
        
        # Denormalize for display
        image_denorm = denormalize_image(image_tensor)
        
        # Plot on corresponding axis
        ax = axes_flat[idx]
        ax.imshow(image_denorm.squeeze(), cmap='gray', vmin=0, vmax=1)
        ax.set_title(f'{label}', fontsize=10)
        ax.axis('off')  # Hide axis ticks
    
    plt.suptitle('Sample Images from MNIST Training Set', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('sample_grid.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nDisplayed {num_samples} images in a {grid_size}x{grid_size} grid")
    print("Figure saved as 'sample_grid.png'")


def visualize_each_digit_class(dataset, samples_per_class=5):
    """
    Display sample images for each digit (0-9).
    
    This is useful to:
    - See the variety within each class
    - Compare different handwriting styles
    - Understand why this is a challenging task
    
    Parameters:
        dataset: The MNIST dataset
        samples_per_class: Number of examples to show for each digit
    """
    
    print("\n" + "=" * 60)
    print("VISUALIZING SAMPLES FROM EACH DIGIT CLASS")
    print("=" * 60)
    
    # Number of digit classes (0-9)
    num_classes = 10
    
    # Create figure: rows = classes, columns = samples per class
    fig, axes = plt.subplots(
        num_classes, 
        samples_per_class, 
        figsize=(samples_per_class * 1.5, num_classes * 1.5)
    )
    
    # Dictionary to track how many samples we've found for each class
    samples_found = {digit: 0 for digit in range(num_classes)}
    
    # Dictionary to store indices of samples for each class
    sample_indices = {digit: [] for digit in range(num_classes)}
    
    # Find samples for each class
    print("\nSearching for samples of each digit...")
    
    dataset_index = 0
    while any(count < samples_per_class for count in samples_found.values()):
        if dataset_index >= len(dataset):
            break
            
        _, label = dataset[dataset_index]
        
        if samples_found[label] < samples_per_class:
            sample_indices[label].append(dataset_index)
            samples_found[label] += 1
            
        dataset_index += 1
    
    # Plot the samples
    for digit in range(num_classes):
        for sample_idx, dataset_idx in enumerate(sample_indices[digit]):
            # Get image
            image_tensor, _ = dataset[dataset_idx]
            image_denorm = denormalize_image(image_tensor)
            
            # Get the axis for this position
            ax = axes[digit, sample_idx]
            
            # Display image
            ax.imshow(image_denorm.squeeze(), cmap='gray', vmin=0, vmax=1)
            ax.axis('off')
            
            # Add row label on the leftmost column
            if sample_idx == 0:
                ax.set_ylabel(f'Digit {digit}', fontsize=10, rotation=0, 
                            labelpad=30, va='center')
    
    plt.suptitle('Sample Images for Each Digit Class (0-9)', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('digit_classes.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nDisplayed {samples_per_class} samples for each of the 10 digit classes")
    print("Figure saved as 'digit_classes.png'")
    
    # Print class distribution information
    print("\n" + "=" * 60)
    print("CLASS DISTRIBUTION IN TRAINING SET")
    print("=" * 60)
    
    # Count samples per class in the entire dataset
    class_counts = {}
    for idx in range(len(dataset)):
        _, label = dataset[idx]
        label = int(label)  # Convert to int for dictionary key
        class_counts[label] = class_counts.get(label, 0) + 1
    
    print("\nNumber of samples per digit:")
    for digit in range(10):
        count = class_counts.get(digit, 0)
        percentage = (count / len(dataset)) * 100
        bar = '█' * int(percentage * 2)  # Visual bar
        print(f"  Digit {digit}: {count:5d} ({percentage:5.2f}%) {bar}")


def visualize_pixel_value_distribution(dataset, num_samples=1000):
    """
    Visualize the distribution of pixel values.
    
    This helps understand:
    - How normalization affects the data
    - The typical range of values the CNN will see
    - Whether there are any outliers
    
    Parameters:
        dataset: The MNIST dataset
        num_samples: Number of images to analyze
    """
    
    print("\n" + "=" * 60)
    print("VISUALIZING PIXEL VALUE DISTRIBUTION")
    print("=" * 60)
    
    # Collect pixel values from multiple images
    all_pixels_normalized = []
    all_pixels_denormalized = []
    
    print(f"\nAnalyzing {num_samples} images...")
    
    for idx in range(min(num_samples, len(dataset))):
        image_tensor, _ = dataset[idx]
        
        # Collect normalized values
        all_pixels_normalized.extend(image_tensor.flatten().tolist())
        
        # Collect denormalized values
        image_denorm = denormalize_image(image_tensor)
        all_pixels_denormalized.extend(image_denorm.flatten().tolist())
    
    # Create histograms
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Left: Denormalized (original) pixel distribution
    ax1 = axes[0]
    ax1.hist(all_pixels_denormalized, bins=50, color='steelblue', 
             edgecolor='black', alpha=0.7)
    ax1.set_title('Original Pixel Value Distribution', fontsize=12)
    ax1.set_xlabel('Pixel Value (0-1)')
    ax1.set_ylabel('Frequency')
    ax1.axvline(x=MNIST_MEAN, color='red', linestyle='--', 
                label=f'Mean: {MNIST_MEAN:.4f}')
    ax1.legend()
    
    # Right: Normalized pixel distribution
    ax2 = axes[1]
    ax2.hist(all_pixels_normalized, bins=50, color='coral', 
             edgecolor='black', alpha=0.7)
    ax2.set_title('Normalized Pixel Value Distribution', fontsize=12)
    ax2.set_xlabel('Normalized Pixel Value')
    ax2.set_ylabel('Frequency')
    ax2.axvline(x=0, color='red', linestyle='--', label='Mean: 0')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('pixel_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nPixel value statistics (from {num_samples} images):")
    print(f"\nOriginal (denormalized):")
    print(f"  - Mean: {np.mean(all_pixels_denormalized):.4f}")
    print(f"  - Std:  {np.std(all_pixels_denormalized):.4f}")
    
    print(f"\nNormalized:")
    print(f"  - Mean: {np.mean(all_pixels_normalized):.4f}")
    print(f"  - Std:  {np.std(all_pixels_normalized):.4f}")
    
    print(f"\nFigure saved as 'pixel_distribution.png'")


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    """
    Main function to run all visualizations.
    """
    
    print("\n" + "=" * 60)
    print("MNIST VISUALIZATION DEMONSTRATION")
    print("=" * 60)
    print("\nThis script creates visualizations to help understand")
    print("the MNIST dataset before training our CNN.")
    
    # Load the dataset
    dataset = load_mnist_for_visualization()
    
    # Run visualizations
    print("\n\n>>> VISUALIZATION 1: Single Image Analysis")
    visualize_single_image(dataset, index=0)
    
    print("\n\n>>> VISUALIZATION 2: Sample Grid")
    visualize_samples_grid(dataset, num_samples=25)
    
    print("\n\n>>> VISUALIZATION 3: Each Digit Class")
    visualize_each_digit_class(dataset, samples_per_class=SAMPLES_PER_DIGIT)
    
    print("\n\n>>> VISUALIZATION 4: Pixel Value Distribution")
    visualize_pixel_value_distribution(dataset, num_samples=1000)
    
    # Summary
    print("\n\n" + "=" * 60)
    print("VISUALIZATION COMPLETE")
    print("=" * 60)
    print("\nKey observations:")
    print("1. Images are 28x28 grayscale (simple but sufficient for digits)")
    print("2. There's variety in handwriting styles within each class")
    print("3. Some digits might be harder to distinguish (e.g., 4 vs 9, 3 vs 8)")
    print("4. Normalization centers the data around 0")
    print("5. Most pixels are near 0 (background), with some high values (ink)")
    print("\nNext step: Run 03_cnn_model.py to see the CNN architecture!")


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()
