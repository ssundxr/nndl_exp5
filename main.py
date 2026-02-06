import argparse
import torch
import data
import model as m
import train
import explain
import sys
import os
from PIL import Image
import torchvision.transforms as transforms

def main():
    parser = argparse.ArgumentParser(description="CNN Classifier for Cats, Dogs, and Birds")
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs')
    parser.add_argument('--test', action='store_true', help='Evaluate on test set')
    parser.add_argument('--predict', type=str, help='Path to image for prediction')
    parser.add_argument('--explain', action='store_true', help='Generate explanation and feature maps')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize Model
    cnn = m.SimpleCNN(num_classes=3)
    
    # Load weights if exist and we are not just training from scratch (unless training, then we might overwrite)
    if os.path.exists("model.pth"):
        try:
            cnn.load_state_dict(torch.load("model.pth", map_location=device))
            # print("Loaded existing model weights.") 
        except:
            print("Could not load existing weights. Starting fresh if training.")
    
    if args.train:
        train_loader, test_loader, classes = data.get_dataloaders()
        train.train_model(cnn, train_loader, epochs=args.epochs, device=device)
        
    if args.test:
        train_loader, test_loader, classes = data.get_dataloaders()
        train.evaluate_model(cnn, test_loader, device=device)
        
    if args.explain:
        # Load a sample image to explain
        print("Selecting a sample image from Test Set for explanation...")
        _, test_loader, classes = data.get_dataloaders(batch_size=1)
        data_iter = iter(test_loader)
        images, labels = next(data_iter)
        
        sample_image = images[0]
        true_label = classes[labels[0]]
        print(f"Explaining image of a: {true_label}")
        
        explain.explain_convolution(cnn, sample_image, save_path='feature_maps.png')
        
    if args.predict:
        img_path = args.predict
        if not os.path.exists(img_path):
            print(f"Error: File {img_path} not found.")
            return
            
        print(f"Predicting for: {img_path}")
        try:
            image = Image.open(img_path).convert('RGB')
            # Resize to 32x32 for CIFAR-10 model ?? 
            # Our model is built for CIFAR size mostly (Linear layer size fixed).
            # Yes, need to resize.
            transform = transforms.Compose([
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
            img_tensor = transform(image).unsqueeze(0).to(device)
            
            cnn.to(device)
            cnn.eval()
            output = cnn(img_tensor)
            _, pred = torch.max(output, 1)
            
            # Reconstruct classes list (hardcoded if not loaded from data)
            # Map: {2: 0, 3: 1, 5: 2} -> ['Bird', 'Cat', 'Dog']
            classes = ['Bird', 'Cat', 'Dog']
            predicted_class = classes[pred.item()]
            
            print(f"Prediction: {predicted_class}")
            
        except Exception as e:
            print(f"Error during prediction: {e}")

    if not (args.train or args.test or args.predict or args.explain):
        print("No action specified. Use --train, --test, --explain or --predict <path>.")
        parser.print_help()

if __name__ == "__main__":
    main()
