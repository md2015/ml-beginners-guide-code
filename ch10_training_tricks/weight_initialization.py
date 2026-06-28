"""
Chapter 10 - Weight Initialization
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

How you initialize weights at the start of training matters a lot.
Wrong initialization = training does not work.
He initialization is the standard choice for ReLU networks.

Requirements: pip install torch
"""

import torch
import torch.nn as nn

# PyTorch uses He initialization automatically for Linear layers.
# But you can set it explicitly like this:
layer = nn.Linear(256, 128)
nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
nn.init.zeros_(layer.bias)   # Zero bias is the standard starting point

print("He (Kaiming) Initialization")
print(f"  Mean:  {layer.weight.data.mean():.6f}")
print(f"  Std:   {layer.weight.data.std():.6f}")
print(f"  Min:   {layer.weight.data.min():.6f}")
print(f"  Max:   {layer.weight.data.max():.6f}")

# Compare: what happens with bad initialization (all zeros)?
bad_layer = nn.Linear(256, 128)
nn.init.zeros_(bad_layer.weight)
nn.init.zeros_(bad_layer.bias)

print("\nBad Initialization (all zeros)")
print(f"  Mean:  {bad_layer.weight.data.mean():.6f}")
print(f"  Std:   {bad_layer.weight.data.std():.6f}")
print("  Every neuron learns the same thing. Network is useless.")

# Xavier initialization (for sigmoid/tanh networks)
xavier_layer = nn.Linear(256, 128)
nn.init.xavier_normal_(xavier_layer.weight)

print("\nXavier Initialization (for sigmoid or tanh)")
print(f"  Mean:  {xavier_layer.weight.data.mean():.6f}")
print(f"  Std:   {xavier_layer.weight.data.std():.6f}")
