# =============================================================================
# MECANUM KINEMATICS - 4-wheel Mecanum drive inverse kinematics
# =============================================================================

import numpy as np
from typing import Tuple, List


class MecanumDrive:
    """
    Mecanum wheel inverse kinematics.

    Wheel layout (top-down view, robot body):
    ```
        Front
      ┌──────────────────────────┐
      │    w1 ○───────────○ w2   │  ← Front-Left / Front-Right
      │     \               /    │
      │      \   ROBOT      /     │
      │       \    BODY   /       │
      │        \         /        │
      │         \       /         │
      │          \     /          │
      │           \   /           │
      │     w4 ○───────────○ w3    │  ← Rear-Left / Rear-Right
      └──────────────────────────┘
           Left               Right

    Mecanum wheel rollers are angled at 45°:
      - Front-Left (w1): Roller angled toward back-right
      - Front-Right (w2): Roller angled toward back-left
      - Rear-Right (w3): Roller angled toward front-left
      - Rear-Left (w4): Roller angled toward front-right

    Forward motion: All wheels spin forward → robot moves +X (forward)
    Strafe right: w1 & w4 forward, w2 & w3 backward → robot moves +Y (right)
    Rotate CW: Left wheels backward, right wheels forward → robot rotates +omega
    """

    def __init__(self,
                 wheel_radius: float = 0.05,
                 L: float = 0.20,
                 W: float = 0.15,
                 max_wheel_speed: float = 10.0,
                 max_linear_speed: float = 1.0,
                 max_angular_speed: float = 3.0):
        """
        Args:
            wheel_radius: Wheel radius in meters
            L: Half the wheelbase length (front-back distance / 2)
            W: Half the wheelbase width (left-right distance / 2)
            max_wheel_speed: Maximum wheel angular velocity (rad/s)
            max_linear_speed: Maximum linear speed (m/s)
            max_angular_speed: Maximum angular speed (rad/s)
        """
        self.R = wheel_radius
        self.L = L
        self.W = W
        self.max_wheel_speed = max_wheel_speed
        self.max_linear_speed = max_linear_speed
        self.max_angular_speed = max_angular_speed

        # Precompute normalization factor for L+W
        self.LW_factor = L + W

    def compute_wheel_speeds(self, vx: float, vy: float, omega: float) -> Tuple[float, float, float, float]:
        """
        Inverse kinematics: Convert body velocities to wheel angular velocities.

        Args:
            vx: Forward/backward velocity (m/s), + = forward
            vy: Left/right strafe velocity (m/s), + = right
            omega: Angular velocity (rad/s), + = counter-clockwise (left turn)

        Returns:
            Tuple (w1, w2, w3, w4) - wheel angular velocities in rad/s
            w1: Front-Left
            w2: Front-Right
            w3: Rear-Right
            w4: Rear-Left
        """
        R, L_, W_ = self.R, self.L, self.W
        d = L_ + W_

        w1 = (vx - vy - d * omega) / R
        w2 = (vx + vy + d * omega) / R
        w3 = (vx + vy - d * omega) / R
        w4 = (vx - vy + d * omega) / R

        return w1, w2, w3, w4

    def normalize_wheel_speeds(self, wheels: Tuple[float, float, float, float]) -> List[float]:
        """
        Normalize wheel speeds so no wheel exceeds max speed.
        This preserves the direction ratio while limiting magnitude.
        """
        w1, w2, w3, w4 = wheels
        max_abs = max(abs(w1), abs(w2), abs(w3), abs(w4))

        if max_abs > self.max_wheel_speed:
            scale = self.max_wheel_speed / max_abs
            w1 *= scale
            w2 *= scale
            w3 *= scale
            w4 *= scale

        return [w1, w2, w3, w4]

    def clamp_velocities(self, vx: float, vy: float,
                         omega: float) -> Tuple[float, float, float]:
        """
        Clamp body velocities to safe limits.
        """
        vx = np.clip(vx, -self.max_linear_speed, self.max_linear_speed)
        vy = np.clip(vy, -self.max_linear_speed, self.max_linear_speed)
        omega = np.clip(omega, -self.max_angular_speed, self.max_angular_speed)
        return vx, vy, omega

    def compute(self, vx: float, vy: float, omega: float) -> List[float]:
        """
        Full pipeline: clamp velocities → compute wheel speeds → normalize.

        Args:
            vx, vy, omega: Desired body velocities

        Returns:
            List [w1, w2, w3, w4] normalized wheel speeds in rad/s
        """
        vx, vy, omega = self.clamp_velocities(vx, vy, omega)
        wheels = self.compute_wheel_speeds(vx, vy, omega)
        return self.normalize_wheel_speeds(wheels)

    def wheels_to_linear_angular(self, wheels: Tuple[float, float, float, float]
                                  ) -> Tuple[float, float, float]:
        """
        Forward kinematics: Convert wheel speeds back to body velocities.
        Useful for odometry / verifying motor outputs.
        """
        w1, w2, w3, w4 = wheels
        R, L_, W_ = self.R, self.L, self.W
        d = L_ + W_

        vx = (w1 + w2 + w3 + w4) * R / 4.0
        vy = (-w1 + w2 + w3 - w4) * R / 4.0
        omega = (-w1 + w2 - w3 + w4) * R / (4.0 * d)

        return vx, vy, omega

    def get_drive_directions(self) -> dict:
        """Return description of how each wheel contributes to motion."""
        return {
            'w1_front_left': {
                'forward': 'forward',
                'strafe_right': 'backward',
                'rotate_ccw': 'backward',
            },
            'w2_front_right': {
                'forward': 'forward',
                'strafe_right': 'forward',
                'rotate_ccw': 'forward',
            },
            'w3_rear_right': {
                'forward': 'forward',
                'strafe_right': 'forward',
                'rotate_ccw': 'backward',
            },
            'w4_rear_left': {
                'forward': 'forward',
                'strafe_right': 'backward',
                'rotate_ccw': 'forward',
            },
        }

    def get_motion_diagram(self) -> str:
        return """
        Movement Reference (Top-Down View):

        FORWARD (+X):      STRAFE RIGHT (+Y):    ROTATE CCW (+omega):
        w1 ●  ● w2         w1 ●  ● w2             w1 ←●  ● w2
        ││││││││           │││││││││              │││││││││
        ▼▼▼▼▼▼▼▼▼          ▼ ▼ ▲ ▼ ▲            ←←←←←←←←←

        w4 ●  ● w3         w4 ●  ● w3             w4 ●←  ● w3
        """
