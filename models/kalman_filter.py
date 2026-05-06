# =============================================================================
# KALMAN FILTER - Smooth tracking state estimation
# =============================================================================

import numpy as np
from typing import Tuple, Optional


class KalmanFilter1D:
    """
    1D Kalman filter for smoothing scalar measurements.
    Used for filtering center_x, center_y, distance individually.
    """
    def __init__(self, process_noise: float = 0.01,
                 measurement_noise: float = 0.1):
        self.q = process_noise   # Process noise covariance
        self.r = measurement_noise  # Measurement noise covariance

        self.x = 0.0     # State estimate
        self.p = 1.0     # Estimate covariance
        self.k = 0.0     # Kalman gain

    def predict(self):
        """Predict step - propagate state forward."""
        self.p = self.p + self.q
        return self.x

    def update(self, measurement: float) -> float:
        """Update step - incorporate measurement."""
        self.k = self.p / (self.p + self.r)
        self.x = self.x + self.k * (measurement - self.x)
        self.p = (1 - self.k) * self.p
        return self.x

    def reset(self, initial_value: float = 0.0):
        """Reset filter to a given initial value."""
        self.x = initial_value
        self.p = 1.0
        self.k = 0.0


class KalmanFilter2D:
    """
    2D Kalman filter for tracking position (cx, cy) with velocity.
    State vector: [cx, cy, vx, vy]
    """
    def __init__(self, dt: float = 1/30,
                 process_noise: float = 0.01,
                 measurement_noise: float = 0.1):
        self.dt = dt

        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ])  # State transition matrix

        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ])  # Measurement matrix

        self.Q = np.eye(4) * process_noise   # Process noise
        self.R = np.eye(2) * measurement_noise  # Measurement noise

        self.x = np.zeros((4, 1))   # State [cx, cy, vx, vy]
        self.P = np.eye(4)          # Covariance

    def predict(self) -> Tuple[float, float]:
        """Predict next state."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return float(self.x[0, 0]), float(self.x[1, 0])

    def update(self, cx: float, cy: float) -> Tuple[float, float]:
        """
        Update with measurement.
        Returns filtered cx, cy.
        """
        z = np.array([[cx], [cy]])
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return float(self.x[0, 0]), float(self.x[1, 0])

    def reset(self, cx: float = 0.0, cy: float = 0.0):
        """Reset filter."""
        self.x = np.array([[cx], [cy], [0.0], [0.0]])
        self.P = np.eye(4)


class MultiDimKalmanFilter:
    """
    Manages multiple independent Kalman filters for tracking:
    - cx (center x)
    - cy (center y)
    - distance
    - area
    """
    def __init__(self, process_noise: float = 0.01,
                 measurement_noise: float = 0.1):
        self.kf_cx = KalmanFilter1D(process_noise, measurement_noise)
        self.kf_cy = KalmanFilter1D(process_noise, measurement_noise)
        self.kf_dist = KalmanFilter1D(process_noise * 2, measurement_noise * 2)
        self.kf_area = KalmanFilter1D(process_noise * 2, measurement_noise * 2)
        self.initialized = False

    def predict(self):
        """Predict all states."""
        return (
            self.kf_cx.predict(),
            self.kf_cy.predict(),
            self.kf_dist.predict(),
            self.kf_area.predict(),
        )

    def update(self, cx: float, cy: float,
               distance: float, area: float) -> Tuple[float, float, float, float]:
        """
        Update all filters with measurements.
        Returns (filtered_cx, filtered_cy, filtered_distance, filtered_area)
        """
        if not self.initialized:
            self.kf_cx.reset(cx)
            self.kf_cy.reset(cy)
            self.kf_dist.reset(distance)
            self.kf_area.reset(area)
            self.initialized = True

        cx = self.kf_cx.update(cx)
        cy = self.kf_cy.update(cy)
        distance = self.kf_dist.update(distance)
        area = self.kf_area.update(area)

        return cx, cy, distance, area

    def reset(self):
        """Reset all filters."""
        self.kf_cx.reset()
        self.kf_cy.reset()
        self.kf_dist.reset()
        self.kf_area.reset()
        self.initialized = False
