# =============================================================================
# CONFIGURATION - All hyperparameters in one place
# =============================================================================

import numpy as np
import platform


def _detect_platform() -> str:
    """Auto-detect running platform for config defaults."""
    sys = platform.system()
    machine = platform.machine().lower()
    if sys == 'Linux' and ('arm' in machine or 'aarch64' in machine):
        try:
            with open('/proc/device-tree/model', 'r', errors='ignore') as f:
                model = f.read().lower()
                if 'raspberry pi 4' in model or 'raspberry pi 5' in model:
                    return 'pi4'
                elif 'raspberry pi' in model:
                    return 'pi'
        except Exception:
            pass
        return 'pi'
    return 'desktop'


def _get_platform_defaults():
    """Return camera/detection defaults tuned for the detected platform."""
    p = _detect_platform()
    if p == 'pi4':
        return {
            'camera': {'width': 320, 'height': 240, 'fps': 15, 'buffer_size': 1},
            'detection': {'model_name': 'yolov8n.pt', 'device': 'cpu', 'conf_threshold': 0.55},
            'performance': {'target_fps': 15, 'skip_frames': 1},
        }
    elif p == 'pi':
        return {
            'camera': {'width': 320, 'height': 240, 'fps': 10, 'buffer_size': 1},
            'detection': {'model_name': 'yolov8n.pt', 'device': 'cpu', 'conf_threshold': 0.6},
            'performance': {'target_fps': 10, 'skip_frames': 2},
        }
    return {}  # desktop uses defaults below


_PLATFORM = _detect_platform()
_PLATFORM_DEFAULTS = _get_platform_defaults()


# ---- Camera Settings ----
CAMERA = {
    'width': _PLATFORM_DEFAULTS.get('camera', {}).get('width', 640),
    'height': _PLATFORM_DEFAULTS.get('camera', {}).get('height', 480),
    'fps': _PLATFORM_DEFAULTS.get('camera', {}).get('fps', 30),
    'buffer_size': _PLATFORM_DEFAULTS.get('camera', {}).get('buffer_size', 2),
}

# ---- YOLO / Detection ----
DETECTION = {
    'model_name': _PLATFORM_DEFAULTS.get('detection', {}).get('model_name', 'yolov8n.pt'),
    'device': _PLATFORM_DEFAULTS.get('detection', {}).get('device', 'cpu'),
    'conf_threshold': _PLATFORM_DEFAULTS.get('detection', {}).get('conf_threshold', 0.5),
    'iou_threshold': 0.4,
    'target_class': 'person',
}

# ---- ByteTrack ----
TRACKING = {
    'track_thresh': 0.5,        # Detection confidence threshold for tracking
    'track_buffer': 30,         # Frames to keep tracks alive after loss
    'match_thresh': 0.8,        # Matching threshold for ByteTrack
    'min_box_area': 400,        # Minimum bounding box area to consider
    'max_time_lost': 30,         # Max frames a track can be lost
}

# ---- Target Selection ----
SELECTION = {
    'default_mode': 'click',   # 'click' (mouse select), 'auto_first', 'auto_largest'
}

# ---- Target Zone (Deadband) ----
TARGET_ZONE = {
    'center_tolerance_x': 40,   # Pixels - target considered centered if within this
    'center_tolerance_y': 30,   # Pixels
    'area_tolerance_pct': 0.10, # 10% - area tolerance (fraction of desired area)
}

# ---- PID Controllers ----
# Error scale: area_error in px^2 (50k at 5m, 275k at 2m for a person).
# Kp = max_output / typical_area_error → tuned from real tracking data.
# At 5m: area ≈ 37k. At 2m: area ≈ 275k. Desired: 2m.
# Kp = 0.5 / 200000 = 2.5e-6 → round to 3.0e-6
# D-term: small to avoid noise amplification on pixel measurements.
PID = {
    'pan': {
        'Kp': 0.005,          # rad/s per pixel
        'Ki': 0.000,
        'Kd': 0.002,            # small D — pixel noise causes omega jitter
        'output_limit': 0.8,  # max angular velocity (rad/s) — smooth turning
        'integral_limit': 0.2,
    },
    'tilt': {
        'Kp': 0.0,            # DISABLED
        'Ki': 0.0,
        'Kd': 0.0,
        'output_limit': 0.0,
        'integral_limit': 0.0,
    },
    'distance': {
        'Kp': 1.0e-5,         # m/s per px^2 — tuned from real data
        'Ki': 0.000000,
        'Kd': 1.0e-7,          # small D to dampen acceleration
        'output_limit': 0.5,   # max forward speed (m/s)
        'integral_limit': 0.1,
    },
    'strafe': {
        'Kp': 0.005,          # m/s per pixel
        'Ki': 0.000,
        'Kd': 0.002,            # small D
        'output_limit': 0.5,   # max strafe speed (m/s)
        'integral_limit': 0.2,
    },
}

# ---- Monocular Depth Estimation ----
DEPTH = {
    'focal_length_px': 600.0,     # Focal length in pixels (calibrate this!)
                                    # Estimate: fx = width * 0.8 to 1.2 depending on camera FOV
    'person_height_m': 1.70,      # Assumed average person height in meters
    'min_distance': 0.3,          # Minimum measurable distance (m)
    'max_distance': 10.0,         # Maximum measurable distance (m)
}

# ---- Desired State ----
DESIRED = {
    'target_center_x_ratio': 0.5,  # Target x at 50% of frame width (centered)
    'target_center_y_ratio': 0.65,  # Target y at 65% of frame height
                                   # Person centroid is naturally in lower half of frame
    'desired_area_ratio': 0.03,    # Desired bbox area as fraction of frame area
                                   # Adjusted by compute_desired_area_from_distance()
    'desired_distance': 2.0,        # Desired following distance in meters
}


def compute_desired_area(focal_length_px: float, desired_distance_m: float,
                          person_height_m: float, frame_w: int, frame_h: int) -> float:
    """
    Compute the expected bounding box area for a person at desired_distance.
    Uses: H_pixel = (f * H_real) / D → area = H_pixel * W_pixel (aspect ratio ~0.5)
    """
    h_px = (focal_length_px * person_height_m) / desired_distance_m
    w_px = h_px * 0.45  # Person aspect ratio: width ~ 45% of height
    return h_px * w_px


# Precompute desired_area based on focal length + desired distance
_DESIRED_AREA = compute_desired_area(
    DEPTH['focal_length_px'],
    DESIRED['desired_distance'],
    DEPTH['person_height_m'],
    CAMERA['width'],
    CAMERA['height'],
)
# Override the desired_area_ratio-derived value
DESIRED['_computed_desired_area'] = _DESIRED_AREA

# ---- Mecanum Robot Dimensions ----
MECANUM = {
    'wheel_radius': 0.05,         # Wheel radius in meters (5 cm)
    'L': 0.20,                    # Half wheelbase length (front-back), meters
    'W': 0.15,                    # Half wheelbase width (left-right), meters
    'max_wheel_speed': 10.0,      # Max wheel angular velocity (rad/s)
    'max_linear_speed': 1.0,      # Max linear speed (m/s)
    'max_angular_speed': 3.0,     # Max angular speed (rad/s)
}

# ---- Obstacle Avoidance ----
OBSTACLE = {
    'enabled': True,
    'min_clearance': 0.5,         # Minimum clearance distance (m)
    'stop_distance': 0.3,         # Distance to stop at (m)
    'safe_classes': [],          # Classes to ignore (empty = avoid all non-person)
    'detection_threshold': 0.6,  # Confidence threshold for obstacle detection
    # Ultrasonic sensors (if available)
    'ultrasonic_enabled': False,
    'ultrasonic_ports': [],       # e.g., ['COM3', '/dev/ttyUSB0']
}

# ---- Serial Communication (Arduino) ----
SERIAL = {
    'enabled': True,
    'port': 'AUTO',               # Serial port ('AUTO' for auto-detect, '/dev/ttyUSB0' on Pi)
    'baudrate': 115200,
    'timeout': 1.0,
    'command_format': 'w1,w2,w3,w4,obstacle\n',
}

# ---- Kalman Filter ----
KALMAN = {
    'enabled': True,
    'process_noise': 0.01,         # Q - process noise (how much state changes)
    'measurement_noise': 0.1,    # R - measurement noise (detection uncertainty)
}

# ---- Visualization ----
VISUAL = {
    'show_fps': True,
    'show_info': True,
    'show_target_zone': True,
    'show_wheel_speeds': True,
    'bbox_thickness': 2,
    'text_scale': 0.6,
    'text_thickness': 1,
    'line_type': 16,              # cv2.LINE_AA
}

# ---- Performance ----
PERFORMANCE = {
    'target_fps': _PLATFORM_DEFAULTS.get('performance', {}).get('target_fps', 20),
    'skip_frames': _PLATFORM_DEFAULTS.get('performance', {}).get('skip_frames', 0),
    'use_half_precision': False,
    'warmup_iters': 3,
}

# ---- Keyboard Controls ----
KEYS = {
    'quit': 'q',
    'select_nearest': 'n',
    'select_largest': 'l',
    'select_first': 'f',
    'deselect': 'd',
    'toggle_obstacle': 'o',
    'toggle_serial': 'p',
    'reset_pid': 'r',
    'toggle_keyboard': 'k',
    'stop': ' ',  # space
}

# ---- Manual / Keyboard Control ----
MANUAL = {
    'linear_speed': 0.8,       # m/s for forward/back/strafe
    'angular_speed': 2.0,     # rad/s for rotation
    'acceleration': 0.1,       # How fast speed ramps up (m/s per frame)
}
