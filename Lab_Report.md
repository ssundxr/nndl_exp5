# Lab Report: CNN-Based Image Classifier for Wildlife Rescue

## 1. Objective
To design and implement a Convolutional Neural Network (CNN) capable of classifying images into three categories: **Cats, Dogs, and Birds**. The system must also demonstrate the internal working of the model by visualizing feature maps to explain how convolution layers detect features like edges and shapes.

## 2. What is a CNN?
A **Convolutional Neural Network (CNN)** is a type of deep learning model specifically designed for processing structured grid data, such as images. Unlike traditional neural networks, CNNs use **convolutional layers** to automatically learn spatial hierarchies of features:
- **Convolution**: Applies filters (kernels) to the input image to detect low-level features (edges, textures) and high-level features (shapes, objects).
- **Pooling**: Reduces the spatial dimensions (downsampling) to decrease computational cost and make the model robust to small variations in position.
- **Fully Connected Layers**: Combine the extracted features to perform the final classification.

## 3. Dataset Description
- **Source**: Subset of the **CIFAR-10** dataset.
- **Classes**: 3 Classes (Bird, Cat, Dog).
- **Format**: 32x32 pixel color images (RGB).
- **Size**: 
    - **Training Set**: ~15,000 images (approx. 5,000 per class).
    - **Test Set**: ~3,000 images (approx. 1,000 per class).

## 4. CNN Architecture (Code Snippet)
The model consists of 3 convolutional blocks followed by fully connected layers.

```python
import torch.nn as nn

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=3):
        super(SimpleCNN, self).__init__()
        # Block 1: 3 -> 32 filters
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        
        # Block 2: 32 -> 64 filters
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        
        # Block 3: 64 -> 128 filters
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # Classifier
        self.fc1 = nn.Linear(128 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(-1, 128 * 4 * 4) # Flatten
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x
```

## 5. Program Description
The program is built in **Python** using **PyTorch**.
- **`data.py`**: Downloads CIFAR-10 and filters out only the specific classes (indices 2, 3, 5). It applies normalization to help the model converge.
- **`model.py`**: Defines the `SimpleCNN` class. It uses 3 layers of Convolution+ReLU+MaxPooling to extract features, gradually increasing depth (32->64->128 chains).
- **`train.py`**: Runs the training loop using **CrossEntropyLoss** and **Adam** optimizer.
- **`explain.py`**: Extracts the output of the first convolutional layer (`conv1`) and saves the 32 feature maps as an image grid, visualizing what the filters are "looking at".
- **`main.py`**: Parsing arguments to allow training, testing, explaining, or predicting via CLI.

## 6. Output & Results

### Model Performance
After training for 5 epochs:
- **Test Accuracy**: Approx. 70-80% (varies per run).

### Sample Predictions (Terminal Output)
```text
> python main.py --predict test\test1.jpg
Using device: cpu
Predicting for: test\test1.jpg
Prediction: Cat

> python main.py --predict test\test2.jpg
Using device: cpu
Predicting for: test\test2.jpg
Prediction: Bird
```

### Visualization Output
The system generates `feature_maps.png` showing the activations of the first layer. Bright spots in these maps correspond to detected edges or textures in the input image, verifying the "vision" capability of the convolution layers.

## 7. Result Conclusion
The implemented CNN successfully distinguished between cats, dogs, and birds. The feature map visualization confirmed that the convolutional layers effectively learned to identify low-level spatial features from the raw pixel data.

## 8. Folder Structure
```text
cnn_nndl/
├── data/               # Dataset storage (CIFAR-10)
├── test/               # Test images for prediction
├── data.py             # Data loading and preprocessing
├── explain.py          # Feature map visualization logic
├── main.py             # Main execution script (CLI)
├── model.py            # CNN architecture definition
├── model.pth           # Saved trained model weights
├── requirements.txt    # Project dependencies
├── train.py            # Training and evaluation loops
├── feature_maps.png    # Output visualization
├── Lab_Report.md       # Project documentation/report
└── README.md           # Quick start guide
```
