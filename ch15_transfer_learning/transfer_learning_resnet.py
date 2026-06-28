"""
Chapter 15 - Transfer Learning with ResNet-50
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

Transfer learning lets you train a powerful model with very little data.
We freeze a pre-trained ResNet-50 and replace only the final layer.
This works well even with just 100-500 images per class.

Requirements: pip install torch torchvision
Put your images in: my_images/class1/ my_images/class2/ etc.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

NUM_CLASSES = 3   # Change this to match your dataset

# 1. Load a model pre-trained on 14 million ImageNet images
model = models.resnet50(weights='IMAGENET1K_V2')

# 2. Freeze all layers (we do not want to change what it already learned)
for param in model.parameters():
    param.requires_grad = False

# 3. Replace only the final layer with one for our classes
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
# Only model.fc will be updated during training

# 4. Set up data loading with augmentation
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),       # Flip left/right randomly
    transforms.RandomRotation(10),           # Rotate up to 10 degrees
    transforms.ColorJitter(brightness=0.2),  # Slightly change brightness
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

transform_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Put images in: my_images/class_name/image.jpg
dataset = ImageFolder('my_images/', transform=transform_train)
loader  = DataLoader(dataset, batch_size=32, shuffle=True)
print(f"Found {len(dataset)} images in {len(dataset.classes)} classes")
print(f"Classes: {dataset.classes}")

# 5. Train ONLY the new head (much faster than full fine-tuning)
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()
device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model     = model.to(device)

print(f"\nTraining on: {device}")
print(f"Only {sum(p.numel() for p in model.fc.parameters()):,} parameters are updated\n")

for epoch in range(10):
    model.train()
    total_loss = 0
    correct    = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct    += (outputs.argmax(1) == labels).sum().item()

    acc = correct / len(dataset)
    print(f"Epoch {epoch+1:2d}/10 | Loss: {total_loss/len(loader):.4f} | Acc: {acc:.1%}")

print("\nDone! Transfer learning with a tiny dataset.")
