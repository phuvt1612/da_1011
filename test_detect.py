import cv2, numpy as np
from models.detector import PersonDetector
from models.tracker import PersonTracker

print("Loading model...")
detector = PersonDetector('yolov8n.pt', device='cpu')
tracker = PersonTracker(tracker_type='bytetrack')

print("Opening camera...")
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
cap.release()

if ret:
    print(f"Frame shape: {frame.shape}")
    yolo_results = detector.detect(frame)
    n_boxes = len(yolo_results.boxes) if yolo_results and yolo_results.boxes else 0
    print(f"YOLO results: {n_boxes} boxes")
    tracks = tracker.update(frame, yolo_results)
    print(f"Tracks: {len(tracks)}")
    for t in tracks:
        print(f"  ID={t['track_id']} bbox={t['bbox']} conf={t['confidence']:.2f}")
else:
    print("No camera frame")
