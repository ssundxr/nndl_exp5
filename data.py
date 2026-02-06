import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np

# CIFAR-10 Class Indices
# 2: bird
# 3: cat
# 5: dog

class CatDogBirdDataset(Dataset):
    def __init__(self, root='./data', train=True, download=True):
        self.cifar = torchvision.datasets.CIFAR10(root=root, train=train, download=download)
        
        # Filter indices
        self.indices = []
        self.targets = []
        
        # Mapping: Bird(2)->0, Cat(3)->1, Dog(5)->2
        self.label_map = {2: 0, 3: 1, 5: 2} # Output classes
        self.class_names = ['Bird', 'Cat', 'Dog']
        
        target_classes = [2, 3, 5]
        
        print(f"Filtering dataset for {self.class_names}...")
        
        for i in range(len(self.cifar)):
            img, label = self.cifar[i]
            if label in target_classes:
                self.indices.append(i)
                self.targets.append(self.label_map[label])
                
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        original_idx = self.indices[idx]
        img, _ = self.cifar[original_idx] # returns PIL image
        label = self.targets[idx]
        
        img = self.transform(img)
        return img, label

def get_dataloaders(batch_size=32):
    print("Initializing Datasets (using CIFAR-10 subset)...")
    train_set = CatDogBirdDataset(train=True)
    test_set = CatDogBirdDataset(train=False)
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    
    classes = train_set.class_names
    
    print(f"Training set size: {len(train_set)}")
    print(f"Test set size: {len(test_set)}")
    
    return train_loader, test_loader, classes
