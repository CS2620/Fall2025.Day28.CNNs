# From Perceptron to Convolutional Neural Network (CNN)
## A Hands-On Learning Journey for Image Processing

### Course Context
This project is designed for sophomore-level image processing students who have already built a perceptron from scratch. We will now extend that knowledge to understand and implement a Convolutional Neural Network (CNN) for handwritten digit recognition using the MNIST dataset.

---

## Learning Objectives

By the end of this lesson, students will be able to:

1. **Understand the limitations of perceptrons** for image classification tasks
2. **Explain why CNNs are better suited** for image processing than fully-connected networks
3. **Describe the key components of a CNN:**
   - Convolutional layers
   - Activation functions (ReLU)
   - Pooling layers (Max Pooling)
   - Flattening
   - Fully connected (Dense) layers
4. **Implement a CNN from scratch** using PyTorch
5. **Train and evaluate** the model on the MNIST dataset
6. **Visualize and interpret** the results

---

## Prerequisites

- Python 3.8 or higher
- Basic understanding of:
  - Perceptrons and neural network fundamentals
  - Matrix operations
  - Gradient descent
  - Backpropagation (conceptual understanding)

---

## From Perceptron to CNN: The Journey

### Step 1: Recall the Perceptron
A perceptron takes inputs, multiplies them by weights, sums them up, and passes through an activation function. For an image, this means flattening all pixels into a 1D array.

**Problem:** A 28x28 MNIST image becomes 784 inputs. The perceptron:
- Loses all spatial information (where pixels are located relative to each other)
- Has no concept of local patterns (edges, corners, curves)
- Requires many parameters for larger images

### Step 2: Why Convolution?
Convolution preserves spatial relationships by:
- Using small filters (kernels) that slide across the image
- Detecting local patterns like edges and textures
- Sharing weights across the image (fewer parameters)
- Building hierarchical features (simple → complex)

### Step 3: CNN Architecture Overview

```
Input Image (28x28x1)
        ↓
[Convolutional Layer 1] → Detect simple features (edges)
        ↓
[ReLU Activation] → Add non-linearity
        ↓
[Max Pooling] → Reduce spatial dimensions, keep important features
        ↓
[Convolutional Layer 2] → Detect complex features (shapes)
        ↓
[ReLU Activation]
        ↓
[Max Pooling]
        ↓
[Flatten] → Convert 2D feature maps to 1D vector
        ↓
[Fully Connected Layer] → Classification
        ↓
[Output Layer] → 10 classes (digits 0-9)
```

---

## Project Structure

```
temp.cnn/
│
├── README.md                    # This file - learning guide
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore file
│
├── 01_data_loader.py           # Step 1: Load and explore MNIST data
├── 02_visualize_data.py        # Step 2: Visualize sample images
├── 03_cnn_model.py             # Step 3: Define the CNN architecture
├── 04_training.py              # Step 4: Train the model
├── 05_evaluation.py            # Step 5: Evaluate and visualize results
├── 06_run_complete.py          # Step 6: Complete pipeline
│
├── 07_model_no_conv.py         # Comparison: Fully connected only (no CNN)
├── 08_model_one_conv.py        # Comparison: Single conv layer
├── 09_compare_architectures.py # Compare all architectures side-by-side
├── 10_harder_dataset_comparison.py # Test on Fashion-MNIST (harder!)
│
├── cnn_model_module.py         # Reusable CNN model definition
│
├── mnist_data/                 # Downloaded MNIST dataset (auto-generated)
└── saved_models/               # Saved trained models (auto-generated)
```

---

## Step-by-Step Instructions

### Step 1: Setup Environment
```bash
pip install -r requirements.txt
```

### Step 2: Understand the Data (01_data_loader.py)
Run this file to:
- Download the MNIST dataset
- Understand the data structure
- See the shapes of training and test sets

### Step 3: Visualize the Data (02_visualize_data.py)
Run this file to:
- Display sample images from each digit class
- Understand what the network will learn

### Step 4: Build the CNN (03_cnn_model.py)
Study this file to understand:
- How convolutional layers are defined
- What each layer does
- How data flows through the network

### Step 5: Train the Model (04_training.py)
Run this file to:
- Train the CNN on MNIST training data
- Observe the training progress
- Save the trained model

### Step 6: Evaluate Results (05_evaluation.py)
Run this file to:
- Test the model on unseen data
- View the confusion matrix
- See examples of correct and incorrect predictions

### Step 7: Complete Pipeline (06_run_complete.py)
Run this file to:
- Execute the entire workflow end-to-end
- Good for demonstration purposes

---

## Key Concepts Explained

### Convolution Operation
A convolution slides a small filter (e.g., 3x3) across the input image. At each position, it computes the element-wise multiplication and sums the results. This creates a "feature map" that highlights where certain patterns appear.

### Stride
Stride determines how many pixels the filter moves at each step. A stride of 1 means the filter moves one pixel at a time (more detailed). A stride of 2 means it moves two pixels (faster, reduces size).

### Padding
Padding adds zeros around the input image border. This helps:
- Preserve the spatial dimensions
- Give edge pixels equal importance

---

### ReLU (Rectified Linear Unit) - Deep Dive

**Mathematical Definition:**
```
f(x) = max(0, x)
```

**Visual Representation:**
```
Output
  |          /
  |         /
  |        /
  |_______/_________ Input
         0
```

**Why ReLU?**

1. **Simplicity:** ReLU is computationally efficient - just a simple threshold operation
2. **Non-linearity:** Despite its simplicity, ReLU introduces non-linearity, allowing the network to learn complex patterns
3. **Sparse Activation:** ReLU outputs zero for negative inputs, leading to sparse representations (many zeros), which can be beneficial for efficiency
4. **Mitigates Vanishing Gradient:** Unlike sigmoid or tanh, ReLU doesn't squash large values, so gradients don't vanish during backpropagation

**Comparison with Other Activation Functions:**

| Function | Formula | Range | Problem |
|----------|---------|-------|---------|
| **Sigmoid** | 1/(1+e^(-x)) | (0, 1) | Vanishing gradients for large |x| |
| **Tanh** | (e^x - e^(-x))/(e^x + e^(-x)) | (-1, 1) | Vanishing gradients for large |x| |
| **ReLU** | max(0, x) | [0, ∞) | "Dying ReLU" for negative inputs |
| **Leaky ReLU** | max(0.01x, x) | (-∞, ∞) | Fixes dying ReLU problem |

**The Dying ReLU Problem:**
If a neuron's weights are updated such that the weighted sum is always negative, the neuron will always output 0 and its gradients will be 0. The neuron effectively "dies" and stops learning. This is why variants like Leaky ReLU exist.

**When to Use ReLU:**
- Hidden layers in deep networks (not output layers)
- CNNs and most modern architectures
- When you want fast training and good gradient flow

---

### Max Pooling - Deep Dive

**What is Pooling?**
Pooling is a downsampling operation that reduces the spatial dimensions (height and width) of feature maps while retaining the most important information.

**Max Pooling Operation:**
```
Input Feature Map (4x4):          After 2x2 Max Pooling (2x2):
+---+---+---+---+                 +---+---+
| 1 | 3 | 2 | 1 |                 | 6 | 8 |
+---+---+---+---+                 +---+---+
| 4 | 6 | 5 | 8 |   ──────────►   | 9 | 7 |
+---+---+---+---+                 +---+---+
| 2 | 9 | 4 | 3 |
+---+---+---+---+
| 1 | 5 | 6 | 7 |
+---+---+---+---+

Each 2x2 region → Maximum value
```

**Why Max Pooling?**

1. **Dimensionality Reduction:** Reduces spatial size by a factor of 2 (with 2x2 pooling), decreasing computation for subsequent layers

2. **Translation Invariance:** The exact position of a feature matters less. A "7" shifted slightly still gets recognized because max pooling captures the feature regardless of small shifts

3. **Feature Selection:** By keeping only the maximum activation, we preserve the most prominent features detected by convolutions

4. **Prevents Overfitting:** By reducing the number of parameters, pooling helps the model generalize better

**Max Pooling vs Average Pooling:**

| Type | Operation | When to Use |
|------|-----------|-------------|
| **Max Pooling** | Takes maximum value | Most CNNs - preserves strongest features |
| **Average Pooling** | Takes average value | When all activations are important |
| **Global Average Pooling** | Average of entire feature map | Often used before final classification |

**Pooling Parameters:**
- **Kernel Size:** Typically 2x2 (reduces dimensions by half)
- **Stride:** Usually equals kernel size (non-overlapping regions)
- **No learnable parameters:** Pooling is a fixed operation

---

### Dropout - Regularization Technique

**What is Dropout?**
Dropout is a regularization technique that randomly "drops out" (sets to zero) a fraction of neurons during training. This prevents the network from relying too heavily on any single neuron.

**Visual Representation:**
```
Without Dropout:                With Dropout (p=0.5):
   ●───●───●                       ●───●───●
   │ × │ × │                       │ × │   │
   ●───●───●                       ●───○───●   (○ = dropped)
   │ × │ × │                       │   │ × │
   ●───●───●                       ○───●───●
   
All neurons active            Random 50% dropped each batch
```

**How Dropout Works:**

1. **During Training:**
   - Each neuron has probability `p` of being dropped (set to 0)
   - Dropped neurons don't participate in forward or backward pass
   - Different neurons are dropped for each training batch
   - Remaining activations are scaled by 1/(1-p) to maintain expected values

2. **During Testing/Inference:**
   - No neurons are dropped
   - All neurons are active
   - Network uses its full capacity for predictions

**Why Dropout Helps:**

1. **Prevents Overfitting:** Forces the network to learn redundant representations. No single neuron can memorize the training data

2. **Ensemble Effect:** Each training step uses a different "subnetwork." The final model is like an ensemble of many networks

3. **Robust Features:** Neurons can't co-adapt (rely on specific other neurons), leading to more robust feature learning

**Typical Dropout Rates:**
- Input layer: 0.2 (drop 20%)
- Hidden layers: 0.5 (drop 50%)
- Convolutional layers: 0.25 (lower rates, as spatial structure is important)

**Code Example:**
```python
import torch.nn as nn

class NetworkWithDropout(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.dropout = nn.Dropout(p=0.5)  # 50% dropout
        self.fc2 = nn.Linear(256, 10)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)  # Apply dropout after activation
        x = self.fc2(x)
        return x
```

---

### Loss Functions - Deep Dive

**What is a Loss Function?**
A loss function measures how wrong the model's predictions are compared to the actual labels. The goal of training is to minimize this loss.

**Cross-Entropy Loss (Used in Classification):**

For multi-class classification, we use **Cross-Entropy Loss** (also called Softmax Loss):

```
Loss = -Σ y_true * log(y_pred)
```

Where:
- `y_true` is a one-hot encoded vector (e.g., [0,0,0,1,0,0,0,0,0,0] for digit 3)
- `y_pred` is the predicted probability distribution from softmax

**Example Calculation:**
```
True label: 3
True one-hot: [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]

Model output (logits): [1.2, 0.5, 0.8, 3.1, 0.2, 0.1, 0.3, 0.4, 0.6, 0.1]
After softmax: [0.08, 0.04, 0.05, 0.54, 0.03, 0.03, 0.03, 0.04, 0.04, 0.03]

Loss = -log(0.54) = 0.62

If model was more confident (predicted 0.95 for class 3):
Loss = -log(0.95) = 0.05  (lower loss = better!)

If model was wrong (predicted 0.10 for class 3):
Loss = -log(0.10) = 2.30  (higher loss = worse!)
```

**Why Cross-Entropy for Classification?**

1. **Probabilistic Interpretation:** Measures how well the predicted probability distribution matches the true distribution

2. **Gradient Behavior:** Provides strong gradients when predictions are wrong, enabling faster learning

3. **Punishes Confident Wrong Predictions:** -log(0.01) = 4.6, while -log(0.5) = 0.69. Being confidently wrong is heavily penalized

**Other Loss Functions:**

| Loss Function | Use Case | Formula |
|---------------|----------|---------|
| **Cross-Entropy** | Classification | -Σ y*log(ŷ) |
| **MSE (Mean Squared Error)** | Regression | (1/n)Σ(y - ŷ)² |
| **MAE (Mean Absolute Error)** | Regression (robust to outliers) | (1/n)Σ|y - ŷ| |
| **Binary Cross-Entropy** | Binary classification | -[y*log(ŷ) + (1-y)*log(1-ŷ)] |

**Loss vs Accuracy:**
- **Loss** is what the optimizer minimizes (continuous, differentiable)
- **Accuracy** is what we care about (discrete, not differentiable)
- A model can have decreasing loss but plateauing accuracy
- Always monitor both during training!

---

## Architecture Comparison Experiments

This project includes scripts to compare different neural network architectures:

| Script | Architecture | Purpose |
|--------|--------------|---------|
| `07_model_no_conv.py` | Fully Connected Only | Baseline - like a multi-layer perceptron |
| `08_model_one_conv.py` | Single Conv Layer | Shows benefit of adding convolution |
| `09_compare_architectures.py` | All Models | Side-by-side comparison with visualizations |

### Why Compare?
By training models with different architectures on the same data, we can empirically demonstrate:
- Why convolutional layers help with image data
- The performance gain from adding more convolutional layers
- The trade-off between model complexity and accuracy

Run `09_compare_architectures.py` to see all comparisons!

---

## Discussion Questions

1. Why do we use multiple convolutional layers instead of just one?
2. What would happen if we removed the pooling layers?
3. How does the number of filters affect the model's capacity?
4. Why do we use ReLU instead of sigmoid in hidden layers?
5. How might this CNN perform on colored images (RGB)?

---

## Extension Activities

1. **Modify the architecture:** Try adding more layers or changing filter sizes
2. **Hyperparameter tuning:** Experiment with learning rate, batch size
3. **Visualize filters:** See what patterns each convolutional filter detects
4. **Data augmentation:** Add rotation/translation to training data
5. **Compare with perceptron:** Train a simple perceptron on the same data

---

## References

- LeCun, Y., et al. (1998). Gradient-based learning applied to document recognition.
- PyTorch Documentation: https://pytorch.org/docs/stable/index.html
- MNIST Database: http://yann.lecun.com/exdb/mnist/

---

## Notes for Instructors

This code is intentionally verbose and heavily commented to serve as a learning tool. In production code, many of these comments would be unnecessary, and the code would be more compact. The goal here is clarity over brevity.

Each Python file can be run independently to demonstrate a specific concept, or the complete pipeline can be run using `06_run_complete.py`.
