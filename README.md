# SecureWear — AI-Powered Worker Safety Detection System

SecureWear is a computer vision project designed to detect Personal Protective Equipment (PPE) compliance and violations on construction sites using a fine-tuned YOLOv8 model and a Python desktop application.

## Features
- **Real-time & Batch Image Detection:** Processes live video feeds or batch images to identify safety equipment compliance.
- **Violation Alerting:** Flags missing PPE such as `NO-Hardhat`, `NO-Mask`, and `NO-Safety Vest`.
- **Desktop Application:** Built using Python, Tkinter, and `ttkbootstrap` for a dark-themed GUI (`worker_safety_gui.py`).
- **Fine-Tuned Object Detection:** Powered by a custom-trained YOLOv8 model (`best.pt`).

## Detection Classes (10 Total)
- **Safe / Compliant:** Hardhat, Mask, Safety Vest, Person, Machinery, Vehicle, Safety Cone
- **Violations:** NO-Hardhat, NO-Mask, NO-Safety Vest

## Model & Performance Details
- **Base Model:** YOLOv8m (Medium)
- **Dataset Size:** 5,208 training, 228 validation, and 164 test images
- **Training Setup:** 50 epochs on Google Colab (Tesla T4), image size 320x320
- **mAP@50:** 89.78%
- **Precision:** 92.45%
- **Recall:** 75.28%

## Project Structure
text
├── app.py                  # Application entry point
├── worker_safety_gui.py    # Desktop GUI implementation
├── best.pt                 # Trained YOLOv8 weights
├── test_images/            # Sample input images for testing
└── output/                 # Detected output image results


## Getting Started

1. Ensure Python dependencies are installed (`ultralytics`, `opencv-python`, `ttkbootstrap`, `torch`, `pillow`).
2. Run the desktop interface:
   bash
   python worker_safety_gui.py
   
3. Select test images from `test_images/` or run the detection workflow.