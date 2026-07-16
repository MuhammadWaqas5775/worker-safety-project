SecureWear — AI-Powered Worker Safety Detection System

Real-time detection of PPE (Personal Protective Equipment) violations on construction sites using YOLOv8 deep learning.

🚧 The Problem


Construction sites account for roughly 20% of all workplace fatalities worldwide, with PPE non-compliance as a leading cause.
Human supervisors can't monitor every worker at once — fatigue and blind spots create dangerous gaps in coverage.
By the time a violation is spotted manually, the damage may already be done.


SecureWear solves this with automatic, accurate, instant AI-powered detection.

✅ The Solution

An end-to-end AI safety monitoring platform with:


Real-Time Detection — processes a live camera feed instantly
Violation Alerts — flags NO-Hardhat, NO-Mask, NO-Safety Vest in real time
Statistics Dashboard — tracks safe vs. violation counts live
Image Batch Mode — process multiple images at once
Desktop Application — built with Python + Tkinter + ttkbootstrap, dark-themed modern GUI


🧠 AI Model — YOLOv8

Uses YOLOv8 (You Only Look Once, 8th generation) for single-pass, real-time object detection:


Backbone (CNN): feature extraction — edges → shapes → objects
Regression: predicts bounding box coordinates (x, y, w, h)
Classification: identifies the object class from 10 safety categories
NMS (Non-Max Suppression): removes duplicate boxes, keeps the highest-confidence detection


Model variant: yolov8m.pt (medium — balances speed and accuracy), pre-trained on COCO (80 classes) and fine-tuned on a custom construction safety dataset.

🏷️ Detection Classes (10 total)

Safe / PresentViolationContextHardhatNO-HardhatMachineryMaskNO-MaskVehicleSafety VestNO-Safety VestPersonSafety Cone

📊 Dataset & Training

Training images5,208Validation images228Test images164Object classes10Base modelYOLOv8m (pre-trained)Epochs50Image size320 × 320Batch size32Initial learning rate0.01Early stopping patience30Platform / GPUGoogle Colab — Tesla T4

Data augmentation used: Mosaic (4-image combine), Mixup, Flip (horizontal), Scale, Translate, HSV color shift, Rotation, Copy-Paste.

🎯 Model Performance

MetricScoreMeaningmAP@5089.78%Mean Average Precision at IoU 0.5Precision92.45%Correct when an alarm is raised (few false alarms)Recall75.28%Real violations caught (~1 in 4 violations may currently be missed — an area for future improvement)

⚖️ Why YOLOv8?

ModelSpeedAccuracyReal-Time CapableFaster R-CNNSlowHigh✗ (two-stage: finds regions, then classifies — too slow for live monitoring)SSDMediumMedium~ (single-shot but less accurate than YOLO)ResNet/VGGMediumHigh✗ (classification only — no bounding boxes, can't locate the violation)YOLOv8FastHigh✓ Best balance of speed + accuracy, active community, easy to train

🔁 Transfer Learning & Fine-Tuning


Pre-trained model — yolov8m.pt, already knows 80 classes from COCO
Fine-tuning — trained further on 5,208 construction safety images
Our model — detects 10 PPE classes at 89%+ mAP accuracy


Benefits: faster training (days → hours), less data needed (works with ~5K images), and higher accuracy by leveraging pre-trained knowledge.

🛠️ Tech Stack


Deep Learning: YOLOv8 (Ultralytics)
Language: Python
GUI: Tkinter + ttkbootstrap
Training: Google Colab (Tesla T4 GPU)


🚀 Getting Started

bash# Clone the repo
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py

📁 Project Structure

worker_safety_project/
├── app.py                  # Main application entry point
├── output/
│   └── worker_safety_gui.py
├── requirements.txt
└── README.md

