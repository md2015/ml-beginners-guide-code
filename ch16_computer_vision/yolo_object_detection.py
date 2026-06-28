"""
Chapter 16 - Object Detection with YOLOv8
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

Detect objects in an image in just a few lines.
YOLOv8 can find 80 different types of objects in real time.

Requirements: pip install ultralytics
"""

from ultralytics import YOLO

# Load the smallest pre-trained model (fastest, good for beginners)
# Options: yolov8n (nano), yolov8s (small), yolov8m (medium), yolov8l (large)
model = YOLO('yolov8n.pt')

# Detect all objects in an image
# Replace 'street_scene.jpg' with any image file you have
results = model('street_scene.jpg')

# Print what was found
print("Objects detected:")
for result in results:
    boxes = result.boxes
    for box in boxes:
        cls   = result.names[int(box.cls)]    # Class name (e.g. 'car', 'person')
        conf  = float(box.conf)                # Confidence score 0 to 1
        x1, y1, x2, y2 = box.xyxy[0]         # Bounding box corners
        print(f"  {cls}: {conf:.1%} confidence at "
              f"[{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")

# Save the image with bounding boxes drawn on it
results[0].save('detected.jpg')
print("\nSaved detected.jpg with bounding boxes")
