"""
03_cnn_model.py - Defining the CNN Architecture
================================================

LEARNING OBJECTIVES:
- Understand each layer of a Convolutional Neural Network
- Learn how data flows through the network
- See how PyTorch defines neural network architectures
- Calculate output dimensions at each layer

ARCHITECTURE OVERVIEW:
This CNN has the following structure:
1. Input: 28x28 grayscale image (1 channel)
2. Convolutional Layer 1: 32 filters, 3x3 kernel
3. ReLU Activation
4. Max Pooling: 2x2
5. Convolutional Layer 2: 64 filters, 3x3 kernel
6. ReLU Activation
7. Max Pooling: 2x2
8. Flatten: Convert 2D feature maps to 1D
9. Fully Connected Layer 1: 128 neurons
10. ReLU Activation
11. Output Layer: 10 neurons (one per digit)
"""

# =============================================================================
# IMPORTS
# =============================================================================

# PyTorch core library
import torch

# Neural network modules
import torch.nn as nn

# Functional API (for activation functions)
import torch.nn.functional as F


# =============================================================================
# CNN MODEL DEFINITION
# =============================================================================

class ConvolutionalNeuralNetwork(nn.Module):
    """
    A Convolutional Neural Network for MNIST digit classification.
    
    This class defines the architecture of our CNN. In PyTorch, we:
    1. Inherit from nn.Module (the base class for all neural networks)
    2. Define layers in __init__
    3. Define the forward pass in forward()
    
    PyTorch automatically handles the backward pass (backpropagation)!
    
    Architecture Summary:
    ---------------------
    Layer                  Output Shape      Parameters
    -----                  ------------      ----------
    Input                  [batch, 1, 28, 28]    0
    Conv1 (32 filters)     [batch, 32, 26, 26]   320
    ReLU                   [batch, 32, 26, 26]   0
    MaxPool (2x2)          [batch, 32, 13, 13]   0
    Conv2 (64 filters)     [batch, 64, 11, 11]   18,496
    ReLU                   [batch, 64, 11, 11]   0
    MaxPool (2x2)          [batch, 64, 5, 5]     0
    Flatten                [batch, 1600]         0
    FC1 (128 neurons)      [batch, 128]          204,928
    ReLU                   [batch, 128]          0
    FC2 (10 neurons)       [batch, 10]           1,290
    ---------------------
    Total Parameters: 225,034
    """
    
    def __init__(self):
        """
        Initialize the CNN layers.
        
        We define all the layers here. The actual computation happens
        in the forward() method.
        """
        
        # IMPORTANT: Always call the parent class __init__ first
        # This sets up the internal PyTorch machinery
        super(ConvolutionalNeuralNetwork, self).__init__()
        
        # =====================================================================
        # CONVOLUTIONAL LAYER 1
        # =====================================================================
        # 
        # Purpose: Detect simple features like edges, corners, and curves
        #
        # Parameters:
        #   - in_channels=1: Input has 1 channel (grayscale image)
        #   - out_channels=32: We use 32 different filters
        #   - kernel_size=3: Each filter is 3x3 pixels
        #   - stride=1: Move the filter 1 pixel at a time
        #   - padding=0: No padding (output will be smaller than input)
        #
        # Each filter learns to detect a different feature.
        # More filters = more features the network can learn.
        #
        # Output size calculation:
        #   output_size = (input_size - kernel_size + 2*padding) / stride + 1
        #   output_size = (28 - 3 + 0) / 1 + 1 = 26
        #   So: [batch, 1, 28, 28] → [batch, 32, 26, 26]
        #
        self.convolutional_layer_1 = nn.Conv2d(
            in_channels=1,      # Grayscale input (1 channel)
            out_channels=32,    # Number of filters (feature detectors)
            kernel_size=3,      # Size of each filter (3x3)
            stride=1,           # How far to move the filter each step
            padding=0           # No zero-padding around the edges
        )
        
        # =====================================================================
        # CONVOLUTIONAL LAYER 2
        # =====================================================================
        #
        # Purpose: Detect complex features by combining simple features
        #
        # Parameters:
        #   - in_channels=32: Input from previous layer has 32 channels
        #   - out_channels=64: We use 64 different filters
        #   - kernel_size=3: Each filter is 3x3 pixels
        #
        # This layer takes the features from Conv1 and combines them
        # to detect more complex patterns (curves, loops, etc.)
        #
        # After MaxPool1: [batch, 32, 13, 13]
        # After Conv2: [batch, 64, 11, 11] (13 - 3 + 1 = 11)
        #
        self.convolutional_layer_2 = nn.Conv2d(
            in_channels=32,     # Input channels from previous conv layer
            out_channels=64,    # Number of filters
            kernel_size=3,      # Size of each filter
            stride=1,           # Step size
            padding=0           # No padding
        )
        
        # =====================================================================
        # MAX POOLING LAYER
        # =====================================================================
        #
        # Purpose: Reduce spatial dimensions while keeping important features
        #
        # How it works:
        #   - Divides the image into non-overlapping 2x2 regions
        #   - Takes the maximum value from each region
        #   - Reduces each dimension by half
        #
        # Benefits:
        #   1. Reduces computation for subsequent layers
        #   2. Provides translation invariance (small shifts don't matter)
        #   3. Focuses on the most prominent features
        #
        # We use the same pooling layer for both conv outputs
        #
        self.max_pooling_layer = nn.MaxPool2d(
            kernel_size=2,      # 2x2 pooling window
            stride=2            # Non-overlapping windows (stride = kernel size)
        )
        
        # =====================================================================
        # FULLY CONNECTED LAYER 1 (Hidden Layer)
        # =====================================================================
        #
        # Purpose: Learn non-linear combinations of features for classification
        #
        # After Conv2 and MaxPool2: [batch, 64, 5, 5]
        # Flattened: [batch, 64 * 5 * 5] = [batch, 1600]
        #
        # This layer connects every input to every output neuron.
        # It's the same as what you learned with perceptrons, but with
        # many more neurons!
        #
        self.fully_connected_layer_1 = nn.Linear(
            in_features=64 * 5 * 5,  # 1600 input features (flattened)
            out_features=128         # 128 neurons in hidden layer
        )
        
        # =====================================================================
        # FULLY CONNECTED LAYER 2 (Output Layer)
        # =====================================================================
        #
        # Purpose: Final classification into 10 digit classes
        #
        # This layer outputs 10 values, one for each digit (0-9).
        # The highest value indicates the predicted digit.
        #
        # Note: We don't apply softmax here because:
        # - CrossEntropyLoss in PyTorch includes softmax internally
        # - This is more numerically stable
        #
        self.fully_connected_layer_2 = nn.Linear(
            in_features=128,    # Input from previous FC layer
            out_features=10     # Output: 10 classes (digits 0-9)
        )
    
    def forward(self, input_tensor):
        """
        Define the forward pass of the network.
        
        This method describes how data flows through the network.
        PyTorch will automatically compute gradients for the backward pass.
        
        Parameters:
            input_tensor: Batch of input images
                         Shape: [batch_size, 1, 28, 28]
        
        Returns:
            output_tensor: Class scores for each image
                          Shape: [batch_size, 10]
        """
        
        # =====================================================================
        # STAGE 1: FIRST CONVOLUTIONAL BLOCK
        # =====================================================================
        
        # Step 1a: Apply first convolution
        # Input: [batch, 1, 28, 28]
        # Output: [batch, 32, 26, 26]
        x = self.convolutional_layer_1(input_tensor)
        
        # Step 1b: Apply ReLU activation
        # ReLU(x) = max(0, x)
        # This adds non-linearity to the network
        # Negative values become 0, positive values stay the same
        x = F.relu(x)
        
        # Step 1c: Apply max pooling
        # Input: [batch, 32, 26, 26]
        # Output: [batch, 32, 13, 13]
        x = self.max_pooling_layer(x)
        
        # =====================================================================
        # STAGE 2: SECOND CONVOLUTIONAL BLOCK
        # =====================================================================
        
        # Step 2a: Apply second convolution
        # Input: [batch, 32, 13, 13]
        # Output: [batch, 64, 11, 11]
        x = self.convolutional_layer_2(x)
        
        # Step 2b: Apply ReLU activation
        x = F.relu(x)
        
        # Step 2c: Apply max pooling
        # Input: [batch, 64, 11, 11]
        # Output: [batch, 64, 5, 5]
        x = self.max_pooling_layer(x)
        
        # =====================================================================
        # STAGE 3: FLATTEN
        # =====================================================================
        
        # Reshape the 3D tensor into a 1D vector (per sample)
        # This prepares the data for the fully connected layers
        # Input: [batch, 64, 5, 5]
        # Output: [batch, 1600]  (64 * 5 * 5 = 1600)
        
        # Get the batch size (first dimension)
        batch_size = x.size(0)
        
        # Flatten: -1 means "infer this dimension"
        x = x.view(batch_size, -1)
        
        # =====================================================================
        # STAGE 4: FULLY CONNECTED LAYERS
        # =====================================================================
        
        # Step 4a: First fully connected layer
        # Input: [batch, 1600]
        # Output: [batch, 128]
        x = self.fully_connected_layer_1(x)
        
        # Step 4b: Apply ReLU activation
        x = F.relu(x)
        
        # Step 4c: Output layer
        # Input: [batch, 128]
        # Output: [batch, 10]
        x = self.fully_connected_layer_2(x)
        
        # Note: We don't apply softmax here
        # The loss function (CrossEntropyLoss) will handle it
        
        return x


# =============================================================================
# HELPER FUNCTIONS FOR UNDERSTANDING THE MODEL
# =============================================================================

def count_parameters(model):
    """
    Count the total number of trainable parameters in the model.
    
    Parameters are the weights and biases that the network learns.
    More parameters = more capacity to learn, but also:
    - More computation required
    - Higher risk of overfitting
    - More training data needed
    
    Parameters:
        model: The neural network model
        
    Returns:
        int: Total number of trainable parameters
    """
    
    total_params = sum(
        parameter.numel()  # numel() = number of elements in tensor
        for parameter in model.parameters()
        if parameter.requires_grad  # Only count trainable parameters
    )
    
    return total_params


def print_layer_details(model):
    """
    Print detailed information about each layer in the model.
    
    This helps understand:
    - What layers are in the network
    - The shape of each layer's parameters
    - How many parameters each layer has
    
    Parameters:
        model: The neural network model
    """
    
    print("\n" + "=" * 70)
    print("LAYER-BY-LAYER ANALYSIS")
    print("=" * 70)
    
    print(f"\n{'Layer Name':<35} {'Shape':<25} {'Parameters':>12}")
    print("-" * 70)
    
    total = 0
    
    # Iterate through all named parameters
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            param_count = parameter.numel()
            total += param_count
            print(f"{name:<35} {str(list(parameter.shape)):<25} {param_count:>12,}")
    
    print("-" * 70)
    print(f"{'TOTAL':<35} {'':<25} {total:>12,}")


def trace_data_flow(model, input_shape=(1, 1, 28, 28)):
    """
    Trace how data flows through the network by showing shapes at each step.
    
    This is crucial for understanding CNNs because the shape of data
    changes as it passes through each layer.
    
    Parameters:
        model: The neural network model
        input_shape: Shape of input tensor (batch_size, channels, height, width)
    """
    
    print("\n" + "=" * 70)
    print("DATA FLOW THROUGH THE NETWORK")
    print("=" * 70)
    
    print(f"\nStarting with input shape: {input_shape}")
    print("(batch_size, channels, height, width)\n")
    
    # Create a dummy input tensor
    x = torch.randn(input_shape)
    
    print(f"{'Step':<5} {'Operation':<30} {'Output Shape':<25}")
    print("-" * 60)
    
    step = 0
    
    # Step 0: Input
    print(f"{step:<5} {'Input':<30} {str(list(x.shape)):<25}")
    step += 1
    
    # Step 1: Conv1
    x = model.convolutional_layer_1(x)
    print(f"{step:<5} {'Conv Layer 1 (32 filters)':<30} {str(list(x.shape)):<25}")
    step += 1
    
    # Step 2: ReLU
    x = F.relu(x)
    print(f"{step:<5} {'ReLU Activation':<30} {str(list(x.shape)):<25}")
    step += 1
    
    # Step 3: MaxPool
    x = model.max_pooling_layer(x)
    print(f"{step:<5} {'Max Pooling (2x2)':<30} {str(list(x.shape)):<25}")
    step += 1
    
    # Step 4: Conv2
    x = model.convolutional_layer_2(x)
    print(f"{step:<5} {'Conv Layer 2 (64 filters)':<30} {str(list(x.shape)):<25}")
    step += 1
    
    # Step 5: ReLU
    x = F.relu(x)
    print(f"{step:<5} {'ReLU Activation':<30} {str(list(x.shape)):<25}")
    step += 1
    
    # Step 6: MaxPool
    x = model.max_pooling_layer(x)
    print(f"{step:<5} {'Max Pooling (2x2)':<30} {str(list(x.shape)):<25}")
    step += 1
    
    # Step 7: Flatten
    batch_size = x.size(0)
    x = x.view(batch_size, -1)
    print(f"{step:<5} {'Flatten':<30} {str(list(x.shape)):<25}")
    step += 1
    
    # Step 8: FC1
    x = model.fully_connected_layer_1(x)
    print(f"{step:<5} {'Fully Connected 1':<30} {str(list(x.shape)):<25}")
    step += 1
    
    # Step 9: ReLU
    x = F.relu(x)
    print(f"{step:<5} {'ReLU Activation':<30} {str(list(x.shape)):<25}")
    step += 1
    
    # Step 10: FC2 (Output)
    x = model.fully_connected_layer_2(x)
    print(f"{step:<5} {'Fully Connected 2 (Output)':<30} {str(list(x.shape)):<25}")
    
    print("-" * 60)
    print("\nFinal output: 10 values (one score per digit class)")


def explain_convolution():
    """
    Provide a detailed explanation of how convolution works.
    """
    
    print("\n" + "=" * 70)
    print("UNDERSTANDING CONVOLUTION")
    print("=" * 70)
    
    print("""
    WHAT IS A CONVOLUTION?
    ----------------------
    A convolution is a mathematical operation that slides a small 
    filter (also called a kernel) across an image, computing the 
    dot product at each position.
    
    EXAMPLE WITH A 3x3 EDGE-DETECTION FILTER:
    
    Input Image Region:     Filter (Kernel):      Output:
    +---+---+---+          +----+----+----+
    | 0 | 0 | 0 |          | -1 | -1 | -1 |
    +---+---+---+    ×     +----+----+----+    =    6
    | 0 | 1 | 1 |          |  0 |  0 |  0 |
    +---+---+---+          +----+----+----+
    | 0 | 1 | 1 |          |  1 |  1 |  1 |
    +---+---+---+          +----+----+----+
    
    Calculation: 
    (0×-1) + (0×-1) + (0×-1) + 
    (0×0)  + (1×0)  + (1×0)  + 
    (0×1)  + (1×1)  + (1×1)  = 0 + 0 + 0 + 0 + 0 + 0 + 0 + 1 + 1 = 2
    
    The filter slides across the entire image, producing an output 
    called a "feature map" that highlights where the pattern appears.
    
    KEY CONCEPTS:
    
    1. FILTERS/KERNELS: Small matrices that detect specific features
       - Horizontal edges, vertical edges, corners, curves, etc.
       - The network LEARNS these filters during training!
    
    2. FEATURE MAPS: Output of applying a filter to an image
       - Higher values = the feature is strongly present
       - Each filter produces one feature map
    
    3. MULTIPLE FILTERS: We use many filters (32 in our first layer)
       - Each learns to detect a different feature
       - Together, they capture various aspects of the image
    
    4. HIERARCHICAL FEATURES:
       - First conv layer: Simple features (edges, lines)
       - Second conv layer: Complex features (curves, corners)
       - Combined: Digit-specific patterns (loops in 8, curves in 3)
    
    COMPARISON WITH PERCEPTRON:
    - Perceptron: Every pixel connects to every output (784 × outputs)
    - CNN: Small filter shared across image (3 × 3 = 9 weights reused)
    - CNN is more efficient and preserves spatial relationships!
    """)


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    """
    Main function to demonstrate the CNN architecture.
    """
    
    print("\n" + "=" * 70)
    print("CONVOLUTIONAL NEURAL NETWORK ARCHITECTURE")
    print("=" * 70)
    print("\nThis script explains and demonstrates the CNN architecture")
    print("that we'll use for MNIST digit classification.")
    
    # Explain convolution first
    explain_convolution()
    
    # Create the model
    print("\n\n>>> CREATING THE MODEL...")
    model = ConvolutionalNeuralNetwork()
    
    # Print the model structure
    print("\n" + "=" * 70)
    print("MODEL STRUCTURE (PyTorch Summary)")
    print("=" * 70)
    print(model)
    
    # Print layer details
    print_layer_details(model)
    
    # Count parameters
    total_params = count_parameters(model)
    print(f"\n\nTotal trainable parameters: {total_params:,}")
    
    # Compare with a simple perceptron
    perceptron_params = 784 * 10 + 10  # weights + biases
    print(f"Comparison - Simple perceptron (784→10): {perceptron_params:,} parameters")
    print(f"Our CNN has {total_params / perceptron_params:.1f}x more parameters")
    print("But achieves much higher accuracy due to its architecture!")
    
    # Trace data flow
    trace_data_flow(model)
    
    # Test forward pass
    print("\n\n" + "=" * 70)
    print("TESTING FORWARD PASS")
    print("=" * 70)
    
    # Create dummy input (batch of 4 images)
    dummy_input = torch.randn(4, 1, 28, 28)
    print(f"\nInput shape: {dummy_input.shape}")
    
    # Forward pass
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    print(f"\nSample output for first image:")
    print(f"Raw scores: {output[0].detach().numpy()}")
    
    # Apply softmax to see probabilities
    probabilities = F.softmax(output[0], dim=0)
    print(f"Probabilities: {probabilities.detach().numpy()}")
    print(f"Predicted class: {torch.argmax(output[0]).item()}")
    
    # Summary
    print("\n\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("""
    Key takeaways:
    
    1. Our CNN has two convolutional layers:
       - Conv1: 32 filters → detect simple features
       - Conv2: 64 filters → detect complex features
    
    2. Max pooling reduces spatial dimensions:
       - 28×28 → 26×26 → 13×13 → 11×11 → 5×5
       - This makes computation manageable
    
    3. Fully connected layers perform classification:
       - Flatten: 64×5×5 = 1600 features
       - FC1: 1600 → 128 neurons
       - FC2: 128 → 10 classes
    
    4. The network has 225,034 trainable parameters:
       - Much more than a perceptron
       - But structured to learn spatial features
    
    Next step: Run 04_training.py to train this model!
    """)


# =============================================================================
# SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()
