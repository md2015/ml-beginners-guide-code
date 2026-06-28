"""
Chapter 16 - Real-Time Webcam Object Detection
Book: Machine Learning: The Complete Beginner's Guide
Author: Md Shafiqul Baten Sumon

Detect objects in real time from your webcam.
Press Q to quit.

Requirements: pip install ultralytics opencv-python
"""

import cv2
from ultralytics import YOLO

model = YOLO('yolov8n.pt')

# Open webcam (0 = default camera)
cap = cv2.VideoCapture(0)

print("Webcam started. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection
    results = model(frame, verbose=False)

    # Draw bounding boxes on the frame
    annotated_frame = results[0].plot()

    cv2.imshow('YOLOv8 Real-Time Detection', annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
