DRONE NAVIGATOR TELEMETRY SYSTEM
Project: Object Detection for Rescue Operations
Author: Rahul K (BE CSE, Anna University)
Model: yolov8n.pt (Nano - Drone Optimized)
ISA Ref: ISA/IND/WT/122/2026

RUN INSTRUCTIONS:
1. pip install ultralytics opencv-python numpy
2. python drone_rescue.py
3. Press 'q' to quit

FEATURES:
- Real-time YOLOv8 inference (30+ FPS)
- Confidence threshold: 0.6
- Target Lock: Middle 20% screen (RED)
- Rescue targets: person, car, truck
- Distance simulation via box height
- NumPy vectorized processing

TESTED ON: Ubuntu 22.04 / Windows 11 / Python 3.11
