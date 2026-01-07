import os
import shutil
import random
from pathlib import Path
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

# Part 1: Environment Setup & Data Subsetting

def create_subset(original_path, subset_path, classes_to_keep=5, images_per_class=100):
    """
    Creates a smaller subset of the image dataset for rapid local testing.
    """
    original_path = Path(original_path)
    subset_path = Path(subset_path)
    
    if subset_path.exists():
        print(f"Subset already exists at {subset_path}")
        return

    # Get all class directories
    class_dirs = [d for d in original_path.iterdir() if d.is_dir()]
    selected_classes = random.sample(class_dirs, min(classes_to_keep, len(class_dirs)))
    
    print(f"Creating subset with {len(selected_classes)} classes, {images_per_class} images each...")
    
    for class_dir in selected_classes:
        dest_dir = subset_path / class_dir.name
        dest_dir.mkdir(parents=True, exist_ok=True)
        
        images = list(class_dir.glob("*"))
        selected_images = random.sample(images, min(images_per_class, len(images)))
        
        for img in selected_images:
            shutil.copy(img, dest_dir / img.name)
            
    print("Subset creation complete.")

# Configuration
DATASET_ROOT = "/home/mooz/Documents/cuda assignment/archive/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)"
SUBSET_ROOT = "/home/mooz/Documents/cuda assignment/subset_dataset"

# Create subsets for train and valid if they exist
for split in ["train", "valid"]:
    split_path = Path(DATASET_ROOT) / split
    if split_path.exists():
        create_subset(split_path, Path(SUBSET_ROOT) / split, classes_to_keep=5, images_per_class=50)

# Part 2: Data Preprocessing & Loading

# Transformations
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# DataLoaders for subset (local)
train_dataset = datasets.ImageFolder(root=os.path.join(SUBSET_ROOT, "train"), transform=transform)
valid_dataset = datasets.ImageFolder(root=os.path.join(SUBSET_ROOT, "valid"), transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False)

print(f"Classes: {train_dataset.classes}")
print(f"Train samples: {len(train_dataset)}, Valid samples: {len(valid_dataset)}")
