"""
Chapter 7 - Debugging a Neural Network Training Loop
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

When your model is not learning, use these three checks:
  1. Data pipeline check: is the input correct?
  2. Overfit one batch: can the model learn at all?
  3. Gradient flow check: are gradients flowing through all layers?

Requirements: pip install torch
"""

import torch
import torch.nn as nn


def check_data_pipeline(train_loader):
    """Check 1: Make sure your input data looks correct."""
    X_batch, y_batch = next(iter(train_loader))

    print("Data Pipeline Check")
    print("-" * 30)
    print(f"Input shape:  {X_batch.shape}")
    print(f"Label shape:  {y_batch.shape}")
    print(f"Input min:    {X_batch.min().item():.3f}")
    print(f"Input max:    {X_batch.max().item():.3f}")
    print(f"Input mean:   {X_batch.mean().item():.3f}")
    print(f"Label values: {y_batch.unique().tolist()}")
    print()


def overfit_one_batch(model, X_tiny, y_tiny, epochs=200):
    """
    Check 2: Can the model learn at all?
    If loss does not reach near zero on a tiny batch, something is broken.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    print("Overfit One Batch Test")
    print("-" * 30)
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        preds = model(X_tiny)
        loss  = criterion(preds, y_tiny)
        loss.backward()
        optimizer.step()
        if epoch % 50 == 0:
            print(f"  Epoch {epoch:3d}: Loss = {loss.item():.6f}")

    if loss.item() < 0.01:
        print("PASS: Model can learn (loss reached near zero)")
    else:
        print("FAIL: Model is NOT learning. Check architecture or loss function.")
    print()


def check_gradient_flow(model):
    """
    Check 3: Are gradients flowing to all layers?
    Vanishing gradients are a common problem in deep networks.
    """
    print("Gradient Flow Check")
    print("-" * 30)
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            status = "OK"
            if grad_norm < 1e-7:
                status = "VANISHING"
            elif grad_norm > 100:
                status = "EXPLODING"
            print(f"  {name:30s}: {grad_norm:.6f}  [{status}]")
        else:
            print(f"  {name:30s}: NO GRADIENT (layer disconnected?)")
