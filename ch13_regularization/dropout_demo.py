"""
Chapter 13 - Dropout Regularization
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

Dropout randomly turns off neurons during training.
This forces the network to learn redundant representations.
Result: better generalization, less overfitting.

IMPORTANT: Dropout is only active in training mode.
It is automatically disabled when you call model.eval().

Requirements: pip install torch
"""

import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Dropout(p=0.3),      # 30% of neurons dropped during training
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Dropout(p=0.3),
    nn.Linear(128, 10)
)

inputs = torch.randn(4, 512)   # Batch of 4 examples

# During training: Dropout is ACTIVE
model.train()
out_train = model(inputs)
print("Training mode:")
print(f"  Output shape: {out_train.shape}")
print(f"  Mean abs value: {out_train.abs().mean().item():.4f}")

# During inference: Dropout is OFF (all neurons active)
model.eval()
with torch.no_grad():
    out_eval = model(inputs)

print("\nEval mode (no Dropout):")
print(f"  Output shape: {out_eval.shape}")
print(f"  Mean abs value: {out_eval.abs().mean().item():.4f}")

print("\nNote: Outputs are different in train vs eval mode.")
print("This is normal and expected. Always use model.eval() when predicting.")
