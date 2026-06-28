"""
Chapter 6 - Build a Neuron From Scratch
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

Before using PyTorch or TensorFlow, let us build a single neuron
using only NumPy. This shows you exactly what is happening inside.
"""

import numpy as np


class Neuron:
    def __init__(self, num_inputs):
        # Small random weights to start
        self.weights = np.random.randn(num_inputs) * 0.01
        self.bias = 0.0

    def relu(self, x):
        """
        ReLU activation function.
        Positive numbers pass through. Negative numbers become zero.
        This is the most common activation in modern networks.
        """
        return max(0, x)

    def sigmoid(self, x):
        """
        Sigmoid activation function.
        Squashes any number into the range 0 to 1.
        Useful for predicting probabilities.
        """
        return 1 / (1 + np.exp(-x))

    def forward(self, inputs):
        """
        Compute the neuron output.
        Step 1: weighted sum (dot product + bias)
        Step 2: activation function
        """
        z = np.dot(self.weights, inputs) + self.bias
        output = self.relu(z)
        return output


# Example: a weather neuron predicting rain signal
# Inputs: [temperature=35, humidity=80, wind=10]
weather_neuron = Neuron(num_inputs=3)

# Set weights manually so we can understand the math
weather_neuron.weights = np.array([0.5, 0.3, -0.2])
weather_neuron.bias = -20

rain_signal = weather_neuron.forward([35, 80, 10])
print(f"Rain signal: {rain_signal}")
# Math: z = 0.5*35 + 0.3*80 + (-0.2)*10 + (-20)
#          = 17.5 + 24 - 2 - 20
#          = 19.5
# ReLU(19.5) = 19.5  (positive so it passes through)
# Strong rain signal!

# Now try with low humidity and low temperature
low_rain_signal = weather_neuron.forward([15, 10, 5])
print(f"Low rain signal: {low_rain_signal}")
# Should be 0 or near 0 (ReLU blocks the negative result)
