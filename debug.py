print("Script started...")

import os
print("Current folder:", os.getcwd())
print("Files here:", os.listdir('.'))

input("Press Enter to continue...")

import cv2
print("OpenCV version:", cv2.__version__)

input("Press Enter to test webcam...")

cap = cv2.VideoCapture(0)
print("Webcam opened:", cap.isOpened())
cap.release()

input("Press Enter to test model...")

from ultralytics import YOLO
print("Looking for model...")

for root, dirs, files in os.walk('.'):
    for f in files:
        if f.endswith('.pt'):
            print("✅ Found model:", os.path.join(root, f))

print("Done!")
input("Press Enter to exit...")