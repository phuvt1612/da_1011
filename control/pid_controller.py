# =============================================================================
# PID CONTROLLER - Proportional-Integral-Derivative Controller
# =============================================================================

import time
import numpy as np
from typing import Optional


class PIDController:
    """
    Discrete-time PID controller with anti-windup and derivative filtering.

    Control law:
        u(t) = Kp * e(t) + Ki * integral(e) + Kd * de/dt

    Features:
    - Anti-windup: Clamps integral term to prevent overshoot
    - Derivative filtering: Smooths derivative to reduce noise
    - Output clamping: Limits maximum output
    - Derivative on measurement: Avoids "derivative kick" on setpoint change
    """

    def __init__(self, kp: float = 1.0, ki: float = 0.0, kd: float = 0.0,
                 output_limit: float = 1.0, integral_limit: float = 0.5,
                 derivative_filter_alpha: float = 0.3):
        """
        Args:
            kp: Proportional gain
            ki: Integral gain
            kd: Derivative gain
            output_limit: Maximum absolute output value
            integral_limit: Maximum absolute integral term
            derivative_filter_alpha: Low-pass filter coefficient for derivative
                                     (0 = no filtering, 1 = full filtering)
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = output_limit
        self.integral_limit = integral_limit
        self.alpha = derivative_filter_alpha

        self.integral = 0.0
        self.prev_error = 0.0
        self.derivative_filtered = 0.0
        self.prev_time: Optional[float] = None
        self.initialized = False

    def compute(self, setpoint: float, measured: float,
                measured_velocity: float = 0.0) -> float:
        """
        Compute PID output.

        Args:
            setpoint: Desired value (target)
            measured: Current measured value
            measured_velocity: Optional - measured rate of change (for D term)

        Returns:
            Control output (clamped to output_limit)
        """
        error = setpoint - measured

        now = time.time()
        if self.prev_time is not None:
            dt = now - self.prev_time
            if dt <= 0:
                dt = 1e-6
        else:
            dt = 1e-6

        p_term = self.kp * error

        self.integral += error * dt
        self.integral = np.clip(self.integral, -self.integral_limit, self.integral_limit)
        i_term = self.ki * self.integral

        if measured_velocity != 0.0:
            d_term = -self.kd * measured_velocity
        else:
            raw_derivative = (error - self.prev_error) / dt
            self.derivative_filtered = (
                self.alpha * self.derivative_filtered
                + (1 - self.alpha) * raw_derivative
            )
            d_term = self.kd * self.derivative_filtered

        output = p_term + i_term + d_term
        output = np.clip(output, -self.output_limit, self.output_limit)

        self.prev_error = error
        self.prev_time = now
        self.initialized = True

        return output

    def reset(self):
        """Reset all internal state (call when switching targets)."""
        self.integral = 0.0
        self.prev_error = 0.0
        self.derivative_filtered = 0.0
        self.prev_time = None
        self.initialized = False

    def set_gains(self, kp: float, ki: float, kd: float):
        """Update PID gains on the fly."""
        self.kp = kp
        self.ki = ki
        self.kd = kd

    def get_gains(self) -> tuple:
        """Return current PID gains."""
        return self.kp, self.ki, self.kd

    def __repr__(self):
        return (f"PIDController(Kp={self.kp:.3f}, Ki={self.ki:.3f}, "
                f"Kd={self.kd:.3f}, limit={self.output_limit:.2f})")
