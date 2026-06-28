"""
Chapter 9 - CNN Filter Visualization
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

See what each CNN filter is detecting.
We use a pre-trained ResNet-50 and visualize its first layer.

Requirements: pip install torch torchvision pillow matplotlib
You need an image file named 'cat.jpg' in this folder.
"""

import torch
import torchvision.models as models
import torchvision.transforms as T
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Load pre-trained ResNet-50
model = models.resnet50(weights='IMAGENET1K_V2')
model.eval()

# We use hooks to capture intermediate layer outputs
activations = {}

def get_activation(name):
    """Returns a hook that stores the layer output."""
    def hook(model, input, output):
        activations[name] = output.detach()
    return hook

# Register hook on the first conv layer inside layer1
model.layer1[0].conv1.register_forward_hook(get_activation('layer1_conv1'))

# Prepare the image
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

try:
    img = Image.open('cat.jpg').convert('RGB')
except FileNotFoundError:
    # Create a random image if no cat.jpg exists
    print("No cat.jpg found. Using a random image instead.")
    img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))

x = transform(img).unsqueeze(0)   # Add batch dimension

# Run the image through the model
with torch.no_grad():
    model(x)

# Visualize the first 16 feature maps
feat = activations['layer1_conv1'][0]   # Shape: [channels, H, W]
print(f"Feature map shape: {feat.shape}")
print(f"Visualizing first 16 of {feat.shape[0]} filters")

fig, axes = plt.subplots(4, 4, figsize=(10, 10))
for i, ax in enumerate(axes.flatten()):
    ax.imshow(feat[i].numpy(), cmap='viridis')
    ax.set_title(f'Filter {i+1}', fontsize=8)
    ax.axis('off')

plt.suptitle('Layer 1 Activations\nEach filter detects a different low-level feature',
             fontsize=12)
plt.tight_layout()
plt.savefig('activations.png', dpi=100)
print("Saved activations.png")
print("You can see edge detectors, color detectors, and texture detectors.")
