# =============================================================================
# CONTROL LOOP - Main feedback controller combining all PID loops
# =============================================================================

import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass

from control.pid_controller import PIDController
from control.mecanum import MecanumDrive


@dataclass
class RobotState:
    """Current state of the robot."""
    vx: float = 0.0        # Forward velocity (m/s)
    vy: float = 0.0        # Strafe velocity (m/s)
    omega: float = 0.0     # Angular velocity (rad/s)
    wheel_speeds: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    distance: float = 0.0   # Estimated distance to target (m)
    ex: float = 0.0         # Horizontal error (px)
    ey: float = 0.0         # Vertical error (px)
    area_error: float = 0.0  # Area error


@dataclass
class TargetInfo:
    """Target tracking information."""
    track_id: int
    cx: float
    cy: float
    area: float
    bbox: Tuple[int, int, int, int]
    distance: float
    velocity: Tuple[float, float] = (0.0, 0.0)  # (vx, vy) pixel/frame
    valid: bool = True


class ControlLoop:
    """
    Main control loop that orchestrates:
    1. Error computation (ex, ey, area error)
    2. Three PID controllers (pan, tilt, distance)
    3. Velocity output (vx, vy, omega)
    4. Mecanum wheel speed computation
    """

    def __init__(self,
                 pid_config: dict,
                 mecanum_config: dict,
                 desired_config: dict,
                 target_zone_config: dict,
                 frame_size: Tuple[int, int] = (640, 480)):
        """
        Args:
            pid_config: Dict of PID parameters (pan, tilt, distance, strafe)
            mecanum_config: Mecanum drive parameters
            desired_config: Desired state (target center, area, distance)
            target_zone_config: Deadband tolerances
            frame_size: (width, height) of input frames
        """
        self.frame_w, self.frame_h = frame_size
        self.frame_center_x = frame_size[0] / 2
        self.frame_center_y = frame_size[1] / 2
        self.frame_area = frame_size[0] * frame_size[1]

        self.desired_center_x = frame_size[0] * desired_config['target_center_x_ratio']
        self.desired_center_y = frame_size[1] * desired_config['target_center_y_ratio']
        # Use pre-computed area from focal_length + desired_distance (in config.py)
        # Fall back to ratio-based if not available
        self.desired_area = desired_config.get('_computed_desired_area', frame_size[0] * frame_size[1] * desired_config['desired_area_ratio'])

        self.center_tol_x = target_zone_config['center_tolerance_x']
        self.center_tol_y = target_zone_config['center_tolerance_y']
        self.area_tol_pct = target_zone_config['area_tolerance_pct']

        self.pid_pan = PIDController(
            kp=pid_config['pan']['Kp'],
            ki=pid_config['pan']['Ki'],
            kd=pid_config['pan']['Kd'],
            output_limit=pid_config['pan']['output_limit'],
            integral_limit=pid_config['pan']['integral_limit'],
        )
        self.pid_tilt = PIDController(
            kp=pid_config['tilt']['Kp'],
            ki=pid_config['tilt']['Ki'],
            kd=pid_config['tilt']['Kd'],
            output_limit=pid_config['tilt']['output_limit'],
            integral_limit=pid_config['tilt']['integral_limit'],
        )
        self.pid_distance = PIDController(
            kp=pid_config['distance']['Kp'],
            ki=pid_config['distance']['Ki'],
            kd=pid_config['distance']['Kd'],
            output_limit=pid_config['distance']['output_limit'],
            integral_limit=pid_config['distance']['integral_limit'],
        )
        self.pid_strafe = PIDController(
            kp=pid_config['strafe']['Kp'],
            ki=pid_config['strafe']['Ki'],
            kd=pid_config['strafe']['Kd'],
            output_limit=pid_config['strafe']['output_limit'],
            integral_limit=pid_config['strafe']['integral_limit'],
        )

        self.mecanum = MecanumDrive(
            wheel_radius=mecanum_config['wheel_radius'],
            L=mecanum_config['L'],
            W=mecanum_config['W'],
            max_wheel_speed=mecanum_config['max_wheel_speed'],
            max_linear_speed=mecanum_config['max_linear_speed'],
            max_angular_speed=mecanum_config['max_angular_speed'],
        )

        self.state = RobotState()

        self._last_vx = 0.0
        self._last_vy = 0.0
        self._last_omega = 0.0

    def compute_errors(self, target: Optional[TargetInfo]) -> Tuple[float, float, float]:
        """
        Compute control errors for the target.

        Args:
            target: Current target info (or None if no target)

        Returns:
            (ex, ey, area_error)
            ex: Horizontal error (positive = target to the right)
            ey: Vertical error (positive = target below center)
            area_error: Difference between desired and current area
        """
        if target is None:
            return 0.0, 0.0, 0.0

        ex = target.cx - self.desired_center_x
        ey = target.cy - self.desired_center_y
        area_error = self.desired_area - target.area

        return ex, ey, area_error

    def is_target_in_zone(self, ex: float, ey: float, area_error: float) -> bool:
        """
        Check if target is within the deadband zone (no control action needed).
        """
        in_x = abs(ex) <= self.center_tol_x
        in_y = abs(ey) <= self.center_tol_y
        area_tol = self.desired_area * self.area_tol_pct
        in_area = abs(area_error) <= area_tol

        return in_x and in_y and in_area

    def compute_velocities(self, target: Optional[TargetInfo],
                          measured_vx: float = 0.0,
                          measured_vy: float = 0.0) -> Tuple[float, float, float]:
        """
        Compute body velocities (vx, vy, omega) from target position.

        Args:
            target: Current target info
            measured_vx, measured_vy: Measured velocity from tracker

        Returns:
            (vx, vy, omega) - body velocities
        """
        ex, ey, area_error = self.compute_errors(target)

        self.state.ex = ex
        self.state.ey = ey
        self.state.area_error = area_error

        if target is None:
            self.state.vx = 0.0
            self.state.vy = 0.0
            self.state.omega = 0.0
            return 0.0, 0.0, 0.0

        omega = self.pid_pan.compute(
            setpoint=self.desired_center_x,
            measured=target.cx,
            measured_velocity=measured_vx,
        )

        # Tilt PID disabled (vertical control doesn't make sense for ground robot)

        vx = self.pid_distance.compute(
            setpoint=self.desired_area,
            measured=target.area,
        )

        # vy: strafe control — target to the left of center → strafe left (vy positive)
        #     target to the right of center → strafe right (vy negative)
        vy = self.pid_strafe.compute(
            setpoint=self.desired_center_x,
            measured=target.cx,
            measured_velocity=measured_vx,
        )

        self.state.vx = vx
        self.state.vy = vy
        self.state.omega = omega

        return vx, vy, omega

    def update(self, target: Optional[TargetInfo],
               measured_vx: float = 0.0,
               measured_vy: float = 0.0) -> RobotState:
        """
        Full update: compute velocities and wheel speeds.

        Args:
            target: Current target info
            measured_vx, measured_vy: Tracker velocity

        Returns:
            Updated RobotState
        """
        vx, vy, omega = self.compute_velocities(target, measured_vx, measured_vy)

        wheel_speeds = self.mecanum.compute(vx, vy, omega)
        self.state.wheel_speeds = tuple(wheel_speeds)

        if target:
            self.state.distance = target.distance

        return self.state

    def reset_pids(self):
        """Reset all PID controllers (call when switching targets)."""
        self.pid_pan.reset()
        self.pid_tilt.reset()
        self.pid_distance.reset()
        self.pid_strafe.reset()

    def update_desired_distance(self, distance: float):
        """Update desired area based on a target distance (meters)."""
        self.desired_area = distance

    def set_frame_size(self, width: int, height: int):
        """Update frame dimensions (call on camera resolution change)."""
        self.frame_w = width
        self.frame_h = height
        self.frame_center_x = width / 2
        self.frame_center_y = height / 2
        self.frame_area = width * height
