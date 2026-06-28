"""
Chapter 11 - Mixed Precision Training
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

Mixed precision uses FP16 for most calculations but FP32 where needed.
Result: roughly 2x faster training and 2x less GPU memory.
Identical accuracy to full precision.

Requirements: pip install torch (CUDA GPU recommended)
"""

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if device.type == 'cpu':
    print("Note: Mixed precision training is most useful on a CUDA GPU.")
    print("Running on CPU for demonstration only.\n")


def train_with_mixed_precision(model, train_loader, optimizer, criterion, epochs=1):
    """
    Standard mixed precision training loop.
    Just two additions over a normal loop:
      1. GradScaler to prevent underflow
      2. autocast context manager for the forward pass
    """
    scaler = GradScaler()   # Scales loss to keep gradients in FP16 range

    model = model.to(device)
    model.train()

    for epoch in range(epochs):
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            with autocast():   # Forward pass in FP16
                outputs = model(X_batch)
                loss    = criterion(outputs, y_batch)

            # Backward pass uses scaled gradients to avoid FP16 underflow
            scaler.scale(loss).backward()
            scaler.step(optimizer)    # Unscales and updates weights
            scaler.update()           # Adjusts the scale for next iteration

        print(f"Epoch {epoch+1}: Loss = {loss.item():.4f}")


# Example usage (replace with your actual model and data)
# model     = YourModel()
# optimizer = torch.optim.Adam(model.parameters())
# criterion = nn.CrossEntropyLoss()
# train_with_mixed_precision(model, train_loader, optimizer, criterion)
print("Import this function and call it with your model and DataLoader.")
