# CNN Image Classifier (Cats, Dogs, Birds)

This project implements a Convolutional Neural Network (CNN) to classify images of Cats, Dogs, and Birds, running entirely in the terminal.

## Features
- **Data Handling**: Automatically downloads CIFAR-10 and filters for the 3 target classes.
- **Model**: Custom CNN architecture defined in `model.py`.
- **Explanation**: Visualizes feature maps to show how the model "sees".
- **CLI**: Simple command-line interface.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Training
Train the model (default 5 epochs):
```bash
python main.py --train --epochs 5
```

### Evaluation
Check accuracy on the test set:
```bash
python main.py --test
```

### Explanation
Generate `feature_maps.png` and a text explanation:
```bash
python main.py --explain
```

### Prediction
Predict a single image:
```bash
python main.py --predict path/to/image.jpg
```

## Files
- `main.py`: Entry point.
- `model.py`: CNN architecture.
- `data.py`: Dataset loading (CIFAR-10 subset).
- `train.py`: Training routines.
- `explain.py`: Visualization logic.
