#!/usr/bin/env python3
# =============================================================================
# MAIN ENTRY POINT - Person Following Robot
# =============================================================================

import sys
import time
import cv2
import argparse
import numpy as np
from typing import Optional

from config import (
    CAMERA, DETECTION, TRACKING, SELECTION, TARGET_ZONE,
    PID, DESIRED, MECANUM, DEPTH, OBSTACLE, SERIAL,
    KALMAN, VISUAL, PERFORMANCE, KEYS, MANUAL, _PLATFORM
)

from models.detector import PersonDetector
from models.tracker import PersonTracker
from models.kalman_filter import MultiDimKalmanFilter
from control.pid_controller import PIDController
from control.mecanum import MecanumDrive
from control.control_loop import ControlLoop, TargetInfo, RobotState
from perception.distance import DistanceEstimator
from perception.obstacle import ObstacleDetector
from hardware.serial_comm import SerialMotorController
from camera_capture.camera_thread import CameraThread
from ui.overlay import OverlayRenderer, DisplayInfo
from stream_server import StreamServer


class PersonFollowingRobot:
    """
    Main orchestrator for the autonomous person-following robot.

    Data flow:
    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
    │ Camera   │───▶│ YOLO     │───▶│ ByteTrack│───▶│ Kalman   │
    │ Thread   │    │ Detect   │    │ Track    │    │ Filter   │
    └──────────┘    └──────────┘    └──────────┘    └────┬─────┘
                                                         │
                                                         ▼
    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
    │ Serial   │◀───│ Mecanum  │◀───│ PID x3   │◀───│ Control  │
    │ → Arduino│    │ Kinemat. │    │ Loops    │    │ Loop     │
    └──────────┘    └──────────┘    └──────────┘    └──────────┘
    """

    def __init__(self, cli_args=None):
        self.running = True
        self.selected_track_id: Optional[int] = None
        self._cli_args = cli_args
        self._headless = (cli_args.headless if cli_args else False)

        self.detector = PersonDetector(
            model_name=DETECTION['model_name'],
            conf_threshold=DETECTION['conf_threshold'],
            iou_threshold=DETECTION['iou_threshold'],
            device=DETECTION['device'],
        )

        self.tracker = PersonTracker(
            tracker_type='bytetrack',
            track_thresh=TRACKING['track_thresh'],
            track_buffer=TRACKING['track_buffer'],
            match_thresh=TRACKING['match_thresh'],
            min_box_area=TRACKING['min_box_area'],
            max_time_lost=TRACKING['max_time_lost'],
        )

        self.distance_estimator = DistanceEstimator(
            focal_length_px=DEPTH['focal_length_px'],
            person_height_m=DEPTH['person_height_m'],
            min_distance=DEPTH['min_distance'],
            max_distance=DEPTH['max_distance'],
        )

        self.obstacle_detector = ObstacleDetector(
            enabled=OBSTACLE['enabled'],
            min_clearance=OBSTACLE['min_clearance'],
            stop_distance=OBSTACLE['stop_distance'],
            detection_threshold=OBSTACLE['detection_threshold'],
        )

        self.serial = SerialMotorController(
            port=SERIAL['port'],
            baudrate=SERIAL['baudrate'],
            timeout=SERIAL['timeout'],
            enabled=SERIAL['enabled'],
        )

        self.kalman = MultiDimKalmanFilter(
            process_noise=KALMAN['process_noise'],
            measurement_noise=KALMAN['measurement_noise'],
        )

        # Camera must be started first so we know the actual frame dimensions
        self.camera = CameraThread(
            camera_index=0,
            width=CAMERA['width'],
            height=CAMERA['height'],
            fps=CAMERA['fps'],
            buffer_size=CAMERA['buffer_size'],
        )

        if not self.camera.start():
            raise RuntimeError("Camera failed to open — check camera index")

        # Use ACTUAL camera dimensions (camera may override resolution)
        actual_w = int(self.camera._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.camera._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # Patch CameraThread so subsequent ops use correct size
        self.camera.width = actual_w
        self.camera.height = actual_h
        self.camera_width = actual_w
        self.camera_height = actual_h

        self.control_loop = ControlLoop(
            pid_config=PID,
            mecanum_config=MECANUM,
            desired_config=DESIRED,
            target_zone_config=TARGET_ZONE,
            frame_size=(actual_w, actual_h),
        )

        self.overlay = OverlayRenderer(
            frame_width=actual_w,
            frame_height=actual_h,
            target_center_x_ratio=DESIRED['target_center_x_ratio'],
            target_center_y_ratio=DESIRED['target_center_y_ratio'],
        )

        # MJPEG stream server for browser preview
        self.stream_server = StreamServer(port=8765)
        self.stream_server.start()

        self.camera.stop()  # will be restarted in run()

        self._frame_count = 0
        self._fps_start = time.time()
        self._fps = 0.0
        self._last_process_time = 0.0
        self._target_lost_frames = 0

        self._keyboard_mode = False  # True = manual control, False = auto follow
        self._manual_vx = 0.0
        self._manual_vy = 0.0
        self._manual_omega = 0.0

        if not self._headless:
            cv2.namedWindow('Person Following Robot')
            cv2.setMouseCallback('Person Following Robot', self._on_mouse_click)

        print("=" * 60)
        print("  PERSON FOLLOWING ROBOT - Initialized")
        print("=" * 60)
        print(f"  Platform: {_PLATFORM.upper()}")
        print(f"  Model: {DETECTION['model_name']}")
        print(f"  Device: {DETECTION['device']}")
        print(f"  Frame size: {actual_w}x{actual_h}")
        print(f"  Stream: http://localhost:8765")
        print(f"  Target FPS: {PERFORMANCE['target_fps']}")
        print(f"  PID Pan: Kp={PID['pan']['Kp']}, Ki={PID['pan']['Ki']}, Kd={PID['pan']['Kd']}")
        print(f"  PID Dist: Kp={PID['distance']['Kp']}, Ki={PID['distance']['Ki']}, Kd={PID['distance']['Kd']}")
        print(f"  Kalman Filter: {'ON' if KALMAN['enabled'] else 'OFF'}")
        print(f"  Obstacle Avoid: {'ON' if OBSTACLE['enabled'] else 'OFF'}")
        print(f"  Serial Comm: {'ON' if SERIAL['enabled'] else 'OFF'}")
        print("=" * 60)
        print("  Controls:")
        print("    ── Target Following ──")
        print("    Click on person  - Select target")
        print("    N               - Auto select nearest")
        print("    L               - Auto select largest")
        print("    F               - Auto select first")
        print("    D               - Deselect target")
        print("    ── Manual Control ──")
        print("    K               - Toggle keyboard/manual mode")
        print("    W/S             - Forward / Backward")
        print("    A/D             - Strafe Left / Right")
        print("    Q/E             - Rotate Left / Right")
        print("    SPACE           - Stop")
        print("    ── System ──")
        print("    O               - Toggle obstacle avoidance")
        print("    P               - Toggle serial comm")
        print("    R               - Reset PID controllers")
        print("    Q / ESC         - Quit")
        print("=" * 60)

    def _on_mouse_click(self, event, x, y, flags, param):
        """Handle mouse click to select a person."""
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        for track in self.tracker.tracks:
            x1, y1, x2, y2 = track['bbox']
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.select_target(track['track_id'])
                return

        print(f"[Selection] Clicked on ({x}, {y}) - no person detected")

    def select_target(self, track_id: int):
        """Set the given track ID as the current target."""
        self.selected_track_id = track_id
        self.control_loop.reset_pids()
        self.kalman.reset()
        self._target_lost_frames = 0
        print(f"[Selection] Selected track ID: {track_id}")

    def deselect_target(self):
        """Clear the current target selection."""
        self.selected_track_id = None
        self.control_loop.reset_pids()
        self.kalman.reset()
        self._target_lost_frames = 0
        print("[Selection] Target deselected")

    def _handle_manual_control(self, key: int):
        """
        Handle keyboard input for manual Mecanum control.
        W/S = forward/back, A/D = strafe, Q/E = rotate, SPACE = stop.
        """
        lin = MANUAL['linear_speed']
        ang = MANUAL['angular_speed']
        acc = MANUAL['acceleration']
        decel = acc * 2  # decel faster than accel

        pressed = {k: False for k in ['w', 's', 'a', 'd', 'q', 'e']}
        if key == ord('w'): pressed['w'] = True
        elif key == ord('s'): pressed['s'] = True
        elif key == ord('a'): pressed['a'] = True
        elif key == ord('d'): pressed['d'] = True
        elif key == ord('q'): pressed['q'] = True
        elif key == ord('e'): pressed['e'] = True

        if key == ord(KEYS['stop']):
            self._manual_vx = 0.0
            self._manual_vy = 0.0
            self._manual_omega = 0.0
            return

        def ramp(current, target):
            if abs(current) < abs(target):
                return current + acc * (1 if target >= 0 else -1)
            elif abs(current) > abs(target):
                return current - decel * (1 if current >= 0 else -1)
            return target

        target_vx = lin if pressed['w'] else (-lin if pressed['s'] else 0.0)
        target_vy = (-lin if pressed['a'] else (lin if pressed['d'] else 0.0))
        target_omega = ang if pressed['q'] else (-ang if pressed['e'] else 0.0)

        self._manual_vx = ramp(self._manual_vx, target_vx)
        self._manual_vy = ramp(self._manual_vy, target_vy)
        self._manual_omega = ramp(self._manual_omega, target_omega)

        self._manual_vx = 0.0 if abs(self._manual_vx) < 0.01 else self._manual_vx
        self._manual_vy = 0.0 if abs(self._manual_vy) < 0.01 else self._manual_vy
        self._manual_omega = 0.0 if abs(self._manual_omega) < 0.01 else self._manual_omega

    def auto_select_target(self, mode: str = 'nearest'):
        """Automatically select a target based on mode."""
        if not self.tracker.tracks:
            print("[Selection] No tracks available")
            return

        if mode == 'nearest':
            track = self.tracker.get_nearest_track(
                (CAMERA['width'] / 2, CAMERA['height'] / 2)
            )
        elif mode == 'largest':
            track = self.tracker.get_largest_track()
        else:
            track = self.tracker.tracks[0] if self.tracker.tracks else None

        if track:
            self.select_target(track['track_id'])

    def get_selected_track(self) -> Optional[dict]:
        """Get the currently selected track, or None."""
        if self.selected_track_id is None:
            return None
        return self.tracker.get_track_by_id(self.selected_track_id)

    def process_frame(self, frame: np.ndarray) -> Optional[TargetInfo]:
        """
        Process a single frame: detect → track → filter → estimate distance.

        Returns:
            TargetInfo for the selected target, or None
        """
        detections = self.detector.detect(frame)

        tracks = self.tracker.update(frame, detections)

        selected_track = self.get_selected_track()

        if selected_track:
            x1, y1, x2, y2 = selected_track['bbox']
            height_px = y2 - y1
            area = selected_track['area']
            cx, cy = selected_track['centroid']
            vx, vy = selected_track['velocity']
            distance = self.distance_estimator.estimate(height_px)

            if KALMAN['enabled']:
                cx, cy, distance, area = self.kalman.update(cx, cy, distance, area)

            self._target_lost_frames = 0

            return TargetInfo(
                track_id=self.selected_track_id,
                cx=cx, cy=cy,
                area=area,
                bbox=(x1, y1, x2, y2),
                distance=distance,
                velocity=(vx, vy),
                valid=True,
            )
        else:
            self._target_lost_frames += 1
            return None

    def run(self):
        """Main execution loop."""
        if not self.camera.start():
            print("[ERROR] Failed to start camera. Exiting.")
            return

        time.sleep(1.0)

        print("\n[System] Starting main loop...\n")

        while self.running:
            frame, timestamp = self.camera.get_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            # ---- INPUT: either keyboard manual or auto-follow ----
            if self._keyboard_mode:
                robot_state = self.control_loop.update(target=None)
                # Override with manual velocities
                wheel_speeds = self.control_loop.mecanum.compute(
                    self._manual_vx, self._manual_vy, self._manual_omega
                )
                status_text = 'MANUAL'
                target_visible = False
                obstacle_flag = 0
                target_info = None
            else:
                target_info = self.process_frame(frame)
                robot_state = self.control_loop.update(
                    target=target_info,
                    measured_vx=target_info.velocity[0] if target_info else 0.0,
                    measured_vy=target_info.velocity[1] if target_info else 0.0,
                )
                wheel_speeds = list(robot_state.wheel_speeds)
                status_text = 'TRACKING' if target_info else 'SEARCHING'
                target_visible = (target_info is not None)
                obstacle_flag = (OBSTACLE['enabled'] and target_info is not None
                                and robot_state.distance < OBSTACLE['stop_distance'])

            # ---- OUTPUT: Serial to Arduino ----
            if SERIAL['enabled'] and self.serial.is_connected:
                self.serial.send_wheel_speeds(wheel_speeds, obstacle_flag)

            # ---- FPS counter ----
            self._frame_count += 1
            elapsed = time.time() - self._fps_start
            if elapsed >= 1.0:
                self._fps = self._frame_count / elapsed
                self._frame_count = 0
                self._fps_start = time.time()

            # ---- Display info ----
            info = DisplayInfo(
                fps=self._fps,
                track_id=self.selected_track_id,
                target_visible=target_visible,
                distance=robot_state.distance if target_info else 0.0,
                vx=self._manual_vx if self._keyboard_mode else robot_state.vx,
                vy=self._manual_vy if self._keyboard_mode else robot_state.vy,
                omega=self._manual_omega if self._keyboard_mode else robot_state.omega,
                wheel_speeds=tuple(wheel_speeds),
                ex=robot_state.ex,
                ey=robot_state.ey,
                area_error=robot_state.area_error,
                target_cx=target_info.cx if target_info else 0.0,
                target_cy=target_info.cy if target_info else 0.0,
                obstacle_detected=bool(obstacle_flag),
                serial_connected=self.serial.is_connected,
                status_text=status_text,
                kalman_enabled=KALMAN['enabled'],
            )

            annotated = self.overlay.render(
                frame=frame,
                detections=self.tracker.tracks,
                info=info,
                selected_track_id=self.selected_track_id,
            )

            # ---- Broadcast to browser via MJPEG stream ----
            try:
                ret2, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ret2:
                    self.stream_server.set_frame(buf.tobytes())
            except Exception:
                pass

            # ---- Debug: print control state every ~2 seconds ----
            if target_info and (self._frame_count % 60 == 0):
                print(f"[DEBUG] target: cx={target_info.cx:.0f} cy={target_info.cy:.0f} "
                      f"area={target_info.area:.0f} dist={target_info.distance:.2f}m")
                print(f"[DEBUG] desired: cx={self.control_loop.desired_center_x:.0f} "
                      f"cy={self.control_loop.desired_center_y:.0f} area={self.control_loop.desired_area:.0f}")
                print(f"[DEBUG] errors: ex={robot_state.ex:.1f} ey={robot_state.ey:.1f} "
                      f"area_err={robot_state.area_error:.0f}")
                print(f"[DEBUG] vels: vx={robot_state.vx:.3f} vy={robot_state.vy:.3f} "
                      f"omega={robot_state.omega:.3f}")
                print(f"[DEBUG] wheels: {wheel_speeds[0]:+.2f} {wheel_speeds[1]:+.2f} "
                      f"{wheel_speeds[2]:+.2f} {wheel_speeds[3]:+.2f}")

            if not self._headless:
                cv2.imshow('Person Following Robot', annotated)
                # waitKey must be called for keyboard events even without imshow on Windows
                key_pressed = cv2.waitKey(1) & 0xFF
            else:
                key_pressed = -1  # No keyboard input in headless mode

            # Always ramp toward held direction
            if key_pressed in [ord('w'), ord('s'), ord('a'), ord('d'),
                                 ord('q'), ord('e'), ord(KEYS['stop'])]:
                self._handle_manual_control(key_pressed)

            # One-shot keys
            if key_pressed == ord(KEYS['quit']) or key_pressed == 27:
                self.running = False
            elif key_pressed == ord(KEYS['select_nearest']):
                self.auto_select_target('nearest')
            elif key_pressed == ord(KEYS['select_largest']):
                self.auto_select_target('largest')
            elif key_pressed == ord(KEYS['select_first']):
                self.auto_select_target('first')
            elif key_pressed == ord(KEYS['deselect']):
                self.deselect_target()
            elif key_pressed == ord(KEYS['toggle_keyboard']):
                self._keyboard_mode = not self._keyboard_mode
                self._manual_vx = 0.0
                self._manual_vy = 0.0
                self._manual_omega = 0.0
                if self._keyboard_mode:
                    self.selected_track_id = None
                mode_name = 'MANUAL' if self._keyboard_mode else 'AUTO-FOLLOW'
                print(f"[Mode] Switched to {mode_name}")

            if not self._keyboard_mode:
                if key_pressed == ord(KEYS['toggle_obstacle']):
                    OBSTACLE['enabled'] = not OBSTACLE['enabled']
                    self.obstacle_detector.enabled = OBSTACLE['enabled']
                    print(f"[Config] Obstacle avoidance: {OBSTACLE['enabled']}")
                elif key_pressed == ord(KEYS['toggle_serial']):
                    SERIAL['enabled'] = not SERIAL['enabled']
                    self.serial.enabled = SERIAL['enabled']
                    print(f"[Config] Serial comm: {SERIAL['enabled']}")
                elif key_pressed == ord(KEYS['reset_pid']):
                    self.control_loop.reset_pids()
                    print("[Config] PID controllers reset")

        self.shutdown()

    def shutdown(self):
        """Clean shutdown."""
        print("\n[System] Shutting down...")
        self.stream_server.stop()
        self.camera.stop()
        self.serial.disconnect()
        cv2.destroyAllWindows()
        print("[System] Goodbye!")


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description='Person Following Robot')
    parser.add_argument('--no-serial', action='store_true',
                        help='Disable serial communication')
    parser.add_argument('--serial-port', type=str, default=None,
                        help='Serial port (e.g. /dev/ttyUSB0, COM3)')
    parser.add_argument('--camera', type=int, default=0,
                        help='Camera index (default: 0)')
    parser.add_argument('--width', type=int, default=None,
                        help='Camera frame width')
    parser.add_argument('--height', type=int, default=None,
                        help='Camera frame height')
    parser.add_argument('--conf', type=float, default=None,
                        help='YOLO confidence threshold')
    parser.add_argument('--model', type=str, default=None,
                        help='YOLO model name (e.g. yolov8n.pt)')
    parser.add_argument('--headless', action='store_true',
                        help='Disable cv2.imshow (for Pi/SSH)')
    return parser.parse_args()


def main():
    """Entry point."""
    args = parse_args()

    # Apply CLI overrides
    if args.no_serial:
        SERIAL['enabled'] = False
    if args.serial_port:
        SERIAL['port'] = args.serial_port
    if args.width:
        CAMERA['width'] = args.width
    if args.height:
        CAMERA['height'] = args.height
    if args.conf:
        DETECTION['conf_threshold'] = args.conf
    if args.model:
        DETECTION['model_name'] = args.model

    try:
        robot = PersonFollowingRobot(args)
        robot.run()
    except KeyboardInterrupt:
        print("\n[System] Interrupted by user")
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
