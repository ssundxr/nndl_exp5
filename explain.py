import torch
import matplotlib.pyplot as plt
import numpy as np
import os

def normalize_image(img):
    img = img - img.min()
    img = img / img.max()
    return img

def explain_convolution(model, image_tensor, save_path='feature_maps.png'):
    print("\n--- Explaining Convolution Layers ---")
    print("Convolutional layers work by sliding small filters (kernels) over the input image.")
    print("Each filter learns to detect specific patterns, such as horizontal lines, vertical edges, or specific colors.")
    print("As the network goes deeper, these features are combined to recognize complex shapes like eyes, ears, or beaks.")
    
    # Get the first layer
    conv1 = model.get_first_conv_layer()
    
    # Ensure model is in eval mode
    model.eval()
    
    with torch.no_grad():
        # Input shape: (1, 3, H, W)
        if len(image_tensor.shape) == 3:
            image_tensor = image_tensor.unsqueeze(0)
            
        # Get feature maps: (1, 32, H, W)
        feature_maps = conv1(image_tensor)
        
    print(f"\nExtracted {feature_maps.shape[1]} feature maps from the first Convolutional Layer.")
    print(f"Saving visualization to {save_path}...")
    
    # Visualize top 16 maps
    num_maps = 16
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    
    for i in range(num_maps):
        ax = axes[i // 4, i % 4]
        fmap = feature_maps[0, i].cpu().numpy()
        
        # Simple normalization for visualization
        ax.imshow(fmap, cmap='viridis')
        ax.axis('off')
        ax.set_title(f'Filter {i+1}')
        
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print("Visualization saved. These maps show the 'edges' and 'activations' the model sees.")
    print("Bright spots indicate where the filter matched a pattern in the image.\n")

