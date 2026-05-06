# =============================================================================
# OBSTACLE AVOIDANCE - Camera-based and sensor-based obstacle detection
# =============================================================================

import numpy as np
from typing import List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class Obstacle:
    """Detected obstacle information."""
    bbox: Tuple[int, int, int, int]
    class_name: str
    confidence: float
    distance: float
    in_path: bool = False


class ObstacleDetector:
    """
    Obstacle avoidance using camera-based detection or ultrasonic sensors.

    Strategy:
    1. Use YOLO to detect non-person objects in front of the robot
    2. Check if obstacles are in the robot's forward path (lower half of frame)
    3. If obstacle is too close → override motor commands to stop/steer

    For ultrasonic sensors (optional):
    - If available, read distance from ultrasonic sensors
    - Override if any sensor reads below threshold
    """

    def __init__(self,
                 enabled: bool = True,
                 min_clearance: float = 0.5,
                 stop_distance: float = 0.3,
                 detection_threshold: float = 0.6,
                 camera_enabled: bool = True,
                 ultrasonic_enabled: bool = False,
                 ultrasonic_ports: list = None):
        """
        Args:
            enabled: Whether obstacle avoidance is active
            min_clearance: Minimum safe distance (m) - robot steers around
            stop_distance: Distance to stop (m) - robot halts
            detection_threshold: YOLO confidence for obstacle detection
            camera_enabled: Use camera for obstacle detection
            ultrasonic_enabled: Use ultrasonic sensors
            ultrasonic_ports: List of serial ports for ultrasonic sensors
        """
        self.enabled = enabled
        self.min_clearance = min_clearance
        self.stop_distance = stop_distance
        self.detection_threshold = detection_threshold
        self.camera_enabled = camera_enabled
        self.ultrasonic_enabled = ultrasonic_enabled

        self._frame_w = 640
        self._frame_h = 480

    def set_frame_size(self, width: int, height: int):
        """Update frame dimensions."""
        self._frame_w = width
        self._frame_h = height

    def is_obstacle_in_path(self, obstacle_bbox: Tuple[int, int, int, int],
                           path_width_ratio: float = 0.6,
                           path_height_ratio: float = 0.4) -> bool:
        """
        Determine if an obstacle is in the robot's forward path.

        The forward path is defined as the lower-center portion of the frame:
        - Width: middle 60% of frame
        - Height: bottom 40% of frame

        Args:
            obstacle_bbox: (x1, y1, x2, y2) of obstacle
            path_width_ratio: How wide the path is (fraction of frame width)
            path_height_ratio: How tall the path zone is (fraction of frame height)

        Returns:
            True if obstacle is in the forward path
        """
        x1, y1, x2, y2 = obstacle_bbox
        obstacle_cx = (x1 + x2) / 2
        obstacle_cy = (y1 + y2) / 2

        w_half = (self._frame_w * path_width_ratio) / 2
        path_x_min = self._frame_w / 2 - w_half
        path_x_max = self._frame_w / 2 + w_half

        path_y_min = self._frame_h * (1 - path_height_ratio)
        path_y_max = self._frame_h

        in_x = path_x_min <= obstacle_cx <= path_x_max
        in_y = path_y_min <= obstacle_cy <= path_y_max

        return in_x and in_y

    def check_obstacles_from_detections(self,
                                       all_detections: List[dict],
                                       target_track_id: int) -> Tuple[bool, Optional[Obstacle]]:
        """
        Check if any non-target detection is an obstacle in our path.

        Args:
            all_detections: All YOLO detections (including persons)
            target_track_id: ID of the person we're following (to ignore)

        Returns:
            (has_obstacle, nearest_obstacle)
        """
        if not self.enabled or not self.camera_enabled:
            return False, None

        has_obstacle = False
        nearest_obs = None
        nearest_dist = float('inf')

        for det in all_detections:
            if det.get('is_target', False):
                continue

            bbox = det['bbox']
            if self.is_obstacle_in_path(bbox):
                confidence = det.get('confidence', 0)
                if confidence < self.detection_threshold:
                    continue

                distance = det.get('distance', 2.0)
                if distance < nearest_dist:
                    nearest_dist = distance
                    has_obstacle = True
                    nearest_obs = Obstacle(
                        bbox=bbox,
                        class_name=det.get('class_name', 'object'),
                        confidence=confidence,
                        distance=distance,
                        in_path=True,
                    )

        return has_obstacle, nearest_obs

    def override_velocities(self, vx: float, vy: float, omega: float,
                           obstacle_distance: Optional[float] = None) -> Tuple[float, float, float]:
        """
        Override velocities if an obstacle is detected.

        Strategy:
        - If obstacle is very close (< stop_distance): full stop
        - If obstacle is in range (< min_clearance): slow down + steer around

        Args:
            vx, vy, omega: Original computed velocities
            obstacle_distance: Distance to nearest obstacle (meters)

        Returns:
            Modified (vx, vy, omega) that avoid the obstacle
        """
        if not self.enabled or obstacle_distance is None:
            return vx, vy, omega

        if obstacle_distance < self.stop_distance:
            return 0.0, 0.0, 0.0

        if obstacle_distance < self.min_clearance:
            scale = (obstacle_distance - self.stop_distance) / (self.min_clearance - self.stop_distance)
            scale = np.clip(scale, 0.0, 1.0)
            return vx * scale, vy * scale, omega

        return vx, vy, omega

    def render_path_zone(self, frame: np.ndarray,
                        path_width_ratio: float = 0.6,
                        path_height_ratio: float = 0.4,
                        color: Tuple[int, int, int] = (0, 100, 255)) -> np.ndarray:
        """
        Draw the forward path zone on the frame for visualization.
        """
        h, w = frame.shape[:2]
        x1 = int(w * (0.5 - path_width_ratio / 2))
        x2 = int(w * (0.5 + path_width_ratio / 2))
        y1 = int(h * (1 - path_height_ratio))
        y2 = int(h)

        overlay = frame.copy()
        cv2 = __import__('cv2')
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
        return frame
