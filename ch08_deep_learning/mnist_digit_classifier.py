"""
Chapter 8 - MNIST Handwritten Digit Classifier
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

We train a neural network to recognize handwritten digits (0-9).
It reaches about 98% accuracy in just 3 epochs.
This is a classic deep learning beginner project.

Requirements: pip install torch torchvision
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


class DigitClassifier(nn.Module):
    """
    A simple feedforward neural network.
    Input: 28x28 pixel image (784 numbers)
    Output: 10 class scores (one per digit)
    """
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),           # 28x28 image -> 784 numbers
            nn.Linear(784, 256),    # 784 inputs -> 256 neurons
            nn.ReLU(),              # Activation function
            nn.Dropout(0.2),        # Randomly drop 20% of neurons
            nn.Linear(256, 128),    # 256 -> 128 neurons
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10),     # 128 -> 10 output classes
        )

    def forward(self, x):
        return self.network(x)


# Load MNIST (downloads automatically on first run)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_data = datasets.MNIST('.', train=True, download=True, transform=transform)
test_data  = datasets.MNIST('.', train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=64, shuffle=False)

# Set up model, loss function, and optimizer
model     = DigitClassifier()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print(f"Training on {len(train_data):,} images")
print(f"Testing on  {len(test_data):,} images\n")

# Training loop
for epoch in range(3):
    model.train()
    running_loss = 0

    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()                        # Clear old gradients
        predictions = model(batch_X)                 # Forward pass
        loss = criterion(predictions, batch_y)       # Compute loss
        loss.backward()                              # Backpropagation
        optimizer.step()                             # Update weights
        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)

    # Evaluate on test set
    model.eval()
    correct = 0
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            preds = model(batch_X).argmax(dim=1)
            correct += (preds == batch_y).sum().item()

    accuracy = correct / len(test_data)
    print(f"Epoch {epoch+1}/3 | Loss: {avg_loss:.4f} | Test Accuracy: {accuracy:.1%}")

print("\nDone! You just trained a neural network that reads handwriting.")
