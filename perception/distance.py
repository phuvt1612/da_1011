# =============================================================================
# DISTANCE ESTIMATION - Monocular depth estimation using person height
# =============================================================================

import numpy as np
from typing import Optional


class DistanceEstimator:
    """
    Monocular distance estimation using known object dimensions.

    Uses the pinhole camera model:
        D = (f * H_real) / H_pixel

    where:
        D       = distance to object (meters)
        f       = focal length (pixels) -- must be calibrated
        H_real  = real-world height of person (~1.7m)
        H_pixel = height of bounding box (pixels)

    Calibration tip: Set focal_length_px by measuring the actual bounding box
    height for a person at a known distance (e.g., 1m, 2m, 3m).
    """

    def __init__(self,
                 focal_length_px: float = 600.0,
                 person_height_m: float = 1.70,
                 min_distance: float = 0.3,
                 max_distance: float = 10.0):
        """
        Args:
            focal_length_px: Focal length in pixels (calibrate for your camera)
            person_height_m: Assumed average person height (meters)
            min_distance: Minimum reliable distance (m)
            max_distance: Maximum distance (m)
        """
        self.focal_length = focal_length_px
        self.person_height = person_height_m
        self.min_distance = min_distance
        self.max_distance = max_distance

    def estimate(self, bbox_height_px: float) -> float:
        """
        Estimate distance given bounding box height in pixels.

        Args:
            bbox_height_px: Height of the person bounding box in pixels

        Returns:
            Estimated distance in meters
        """
        if bbox_height_px <= 0:
            return self.max_distance

        distance = (self.focal_length * self.person_height) / bbox_height_px
        return np.clip(distance, self.min_distance, self.max_distance)

    def estimate_from_bbox(self, bbox: tuple) -> float:
        """
        Estimate distance from bounding box (x1, y1, x2, y2).

        Args:
            bbox: (x1, y1, x2, y2) bounding box

        Returns:
            Estimated distance in meters
        """
        _, y1, _, y2 = bbox
        height_px = y2 - y1
        return self.estimate(height_px)

    def calibrate(self, measured_distance: float, observed_bbox_height: float) -> float:
        """
        Calibrate focal length given a known distance and observed bbox.

        Call this with ground-truth measurements:
            estimator.calibrate(measured_distance=2.0, observed_bbox_height=320)
            → Updates self.focal_length

        Args:
            measured_distance: Actual distance in meters
            observed_bbox_height: Observed bounding box height in pixels

        Returns:
            New calibrated focal length
        """
        if observed_bbox_height > 0:
            new_focal = (measured_distance * observed_bbox_height) / self.person_height
            self.focal_length = new_focal
        return self.focal_length

    def get_height_from_distance(self, distance: float) -> float:
        """
        Given a distance, what bounding box height should we expect?
        Useful for inverse calculations.
        """
        return (self.focal_length * self.person_height) / distance if distance > 0 else 0

    def set_focal_length(self, fx: float, fy: float = None):
        """Manually set focal length. Uses average if only fx provided."""
        if fy is None:
            fy = fx
        self.focal_length = (fx + fy) / 2.0
