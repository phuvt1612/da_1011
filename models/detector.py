# =============================================================================
# DETECTOR MODULE - YOLOv8 / YOLOv11 Person Detection
# =============================================================================

import cv2
import numpy as np
from ultralytics import YOLO
from typing import Optional, List


class PersonDetector:
    """
    Person detector using YOLOv8n or YOLOv11n.
    Returns bounding boxes for detected persons only.
    """

    def __init__(self, model_name: str = 'yolov8n.pt',
                 conf_threshold: float = 0.5,
                 iou_threshold: float = 0.4,
                 device: str = 'cpu'):
        """
        Args:
            model_name: YOLO model file or name (e.g. 'yolov8n.pt', 'yolov11n.pt')
            conf_threshold: Minimum confidence for a detection
            iou_threshold: NMS IOU threshold
            device: 'cpu', 'cuda', or 'mps' (Apple Silicon)
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.person_class_id = 0  # COCO class ID for "person"

        self.model = YOLO(model_name)
        if hasattr(self.model, 'names'):
            self.class_names = self.model.names
        else:
            self.class_names = {0: 'person'}

        self._warmup()

    def _warmup(self):
        """Warmup model with a dummy inference."""
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self.model(dummy, verbose=False, device=self.device)

    def detect(self, frame: np.ndarray):
        """
        Detect persons in a frame.

        Args:
            frame: BGR image from OpenCV

        Returns:
            Raw YOLO Results object for the first frame.
            Use .boxes.xyxy, .boxes.conf, .boxes.cls to access data.
        """
        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=[self.person_class_id],
            verbose=False,
            device=self.device,
        )
        return results[0] if results else None

    def detect_as_dicts(self, frame: np.ndarray) -> List[dict]:
        """
        Detect persons and return as list of dicts.

        Args:
            frame: BGR image from OpenCV

        Returns:
            List of dicts with keys: 'bbox' (x1,y1,x2,y2), 'confidence', 'class_id'
        """
        results = self.detect(frame)
        detections = []

        if results is not None and results.boxes is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            cls_ids = results.boxes.cls.cpu().numpy().astype(int)

            for box, conf, cls_id in zip(boxes, confs, cls_ids):
                x1, y1, x2, y2 = box
                detections.append({
                    'bbox': (int(x1), int(y1), int(x2), int(y2)),
                    'confidence': float(conf),
                    'class_id': int(cls_id),
                })

        return detections

    def get_person_count(self, frame: np.ndarray) -> int:
        """Quick check: how many persons are in frame?"""
        return len(self.detect_as_dicts(frame))

    def draw_detections(self, frame: np.ndarray,
                        detections: List[dict],
                        color: tuple = (0, 255, 0),
                        thickness: int = 2) -> np.ndarray:
        """
        Draw detection boxes on frame.
        Utility method for debugging.
        """
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
            label = f"{det['confidence']:.2f}"
            cv2.putText(annotated, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness)
        return annotated
