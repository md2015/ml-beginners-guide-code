"""
Chapter 3 - Vectors and Matrices with NumPy
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

This is the math that powers every ML model.
Do not worry if it looks scary. Just run it line by line.
"""

import numpy as np

# --- VECTORS ---
# A vector is just a list of numbers.
# One training example = one vector.

x = np.array([35, 0.78, 120])   # [temperature, humidity, wind speed]
print("One training example:", x)
print("Shape:", x.shape)         # (3,) means 3 features

# --- MATRICES ---
# A matrix is a table of numbers.
# Your whole dataset = one matrix.

X = np.array([
    [35, 0.78, 120],   # Example 1
    [28, 0.60, 80],    # Example 2
    [40, 0.90, 200],   # Example 3
    [22, 0.45, 60],    # Example 4
    [31, 0.70, 100],   # Example 5
])
print("\nDataset matrix:")
print(X)
print("Shape:", X.shape)   # (5, 3) means 5 examples, 3 features

# --- MATRIX MULTIPLICATION ---
# This is how a model applies weights to all examples at once.

weights = np.array([0.5, 0.3, -0.2])
predictions = X @ weights   # @ means matrix multiply
print("\nPredictions:", predictions)   # One number per example

# --- DOT PRODUCT ---
# Measures similarity between two vectors.

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
similarity = np.dot(a, b)   # = 1*4 + 2*5 + 3*6 = 32
print("\nDot product:", similarity)

# --- VECTOR MAGNITUDE ---
# How long is the vector?

magnitude = np.linalg.norm(a)
print("Magnitude of a:", round(magnitude, 3))

# --- COSINE SIMILARITY ---
# Are two vectors pointing in the same direction?
# 1.0 = identical direction, 0 = unrelated, -1 = opposite

cos_sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
print("Cosine similarity:", round(cos_sim, 3))
