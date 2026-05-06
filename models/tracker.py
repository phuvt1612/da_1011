# =============================================================================
# TRACKER MODULE - ByteTrack / BoT-SORT integration via Ultralytics
# =============================================================================

import numpy as np
from typing import List, Optional, Tuple
from collections import defaultdict

from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.trackers.bot_sort import BOTSORT


class PersonTracker:
    """
    Multi-object tracker for persons using ByteTrack or BoT-SORT.
    Wraps the ultralytics built-in tracking.

    The correct way to call ByteTrack in ultralytics 8.4.x is:
        det = result.boxes.cpu().numpy()   # (N, 6): [x1,y1,x2,y2,conf,cls]
        tracks = tracker.update(det, img)

    Usage:
        tracker = PersonTracker(tracker_type='bytetrack')
        tracks = tracker.update(frame, yolo_results)
    """

    def __init__(self,
                 tracker_type: str = 'bytetrack',
                 track_thresh: float = 0.5,
                 track_buffer: int = 30,
                 match_thresh: float = 0.8,
                 min_box_area: float = 400,
                 max_time_lost: int = 30):
        """
        Args:
            tracker_type: 'bytetrack' or 'botsort'
            track_thresh: Detection confidence threshold for tracking
            track_buffer: Frames to keep dead tracks
            match_thresh: Matching threshold for data association
            min_box_area: Min bbox area to consider
            max_time_lost: Max frames a track can be "lost" before removal
        """
        self.tracker_type = tracker_type.lower()
        self.tracks = []
        self._track_history = defaultdict(list)

        self._args = type('Args', (), {
            'track_thresh': track_thresh,
            'track_buffer': track_buffer,
            'match_thresh': match_thresh,
            'min_box_area': min_box_area,
            'max_time_lost': max_time_lost,
            'mot20': False,
            'track_high_thresh': track_thresh,
            'track_low_thresh': 0.1,
            'new_track_thresh': 0.5,
            'fuse_score': False,
            'with_reid': False,
        })()

        if self.tracker_type == 'botsort':
            self.tracker = BOTSORT(
                args=self._args,
                frame_rate=30,
            )
        else:
            self.tracker = BYTETracker(
                args=self._args,
            )

    def update(self, frame: np.ndarray, yolo_results) -> List[dict]:
        """
        Update tracker with current frame and YOLO results.

        ByteTrack expects det as numpy array (N, 6): [x1,y1,x2,y2,conf,cls]
        followed by the image for GMC motion compensation.

        Args:
            frame: BGR image (used for GMC global motion compensation)
            yolo_results: YOLO Results object from detector.detect()

        Returns:
            List of active track dicts with keys:
            'bbox', 'track_id', 'confidence', 'cls', 'centroid' (cx, cy),
            'area', 'velocity' (vx, vy)
        """
        if yolo_results is None or yolo_results.boxes is None or len(yolo_results.boxes) == 0:
            self.tracks = []
            return []

        det = yolo_results.boxes.cpu().numpy()
        tracked_objects = self.tracker.update(det, frame)

        self.tracks = []
        for obj in tracked_objects:
            obj = np.asarray(obj)
            if obj.size < 5:
                continue

            x1, y1, x2, y2 = float(obj[0]), float(obj[1]), float(obj[2]), float(obj[3])
            track_id = int(obj[4])
            conf = float(obj[5]) if obj.size > 5 else 1.0
            cls = int(obj[6]) if obj.size > 6 else 0

            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            area = (x2 - x1) * (y2 - y1)

            self._track_history[int(track_id)].append((cx, cy))
            if len(self._track_history[int(track_id)]) > 10:
                self._track_history[int(track_id)].pop(0)

            history = self._track_history[int(track_id)]
            vx, vy = 0.0, 0.0
            if len(history) >= 2:
                vx = cx - history[-2][0]
                vy = cy - history[-2][1]

            self.tracks.append({
                'bbox': (int(x1), int(y1), int(x2), int(y2)),
                'track_id': int(track_id),
                'confidence': float(conf),
                'cls': int(cls),
                'centroid': (cx, cy),
                'area': area,
                'velocity': (vx, vy),
            })

        return self.tracks

    def get_track_by_id(self, track_id: int) -> Optional[dict]:
        """Get the most recent track with given ID."""
        for track in self.tracks:
            if track['track_id'] == track_id:
                return track
        return None

    def get_all_track_ids(self) -> List[int]:
        """Get all active track IDs."""
        return [t['track_id'] for t in self.tracks]

    def get_nearest_track(self, frame_center: Tuple[float, float]) -> Optional[dict]:
        """
        Get the track whose centroid is closest to frame center.
        Useful for auto-selecting a target.
        """
        if not self.tracks:
            return None
        cx_frame, cy_frame = frame_center
        nearest = None
        min_dist = float('inf')
        for track in self.tracks:
            cx, cy = track['centroid']
            dist = np.sqrt((cx - cx_frame)**2 + (cy - cy_frame)**2)
            if dist < min_dist:
                min_dist = dist
                nearest = track
        return nearest

    def get_largest_track(self) -> Optional[dict]:
        """Get the track with the largest bounding box area."""
        if not self.tracks:
            return None
        return max(self.tracks, key=lambda t: t['area'])
