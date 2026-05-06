# =============================================================================
# UI OVERLAY - Visualization and on-screen display (OSD)
# =============================================================================

import cv2
import numpy as np
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass


@dataclass
class DisplayInfo:
    """Information to display on the overlay."""
    fps: float = 0.0
    track_id: Optional[int] = None
    target_visible: bool = False
    distance: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    omega: float = 0.0
    wheel_speeds: Tuple[float, float, float, float] = (0, 0, 0, 0)
    ex: float = 0.0
    ey: float = 0.0
    area_error: float = 0.0
    target_cx: float = 0.0
    target_cy: float = 0.0
    obstacle_detected: bool = False
    serial_connected: bool = False
    status_text: str = 'WAITING'
    kalman_enabled: bool = False


class OverlayRenderer:
    """
    Renders OSD (On-Screen Display) overlay on the camera feed.

    Visual elements:
    1. Target bounding box (green, thick) with ID label
    2. Other tracked persons (blue, thin)
    3. Target center dot + crosshair
    4. Target zone (center rectangle, dashed)
    5. Obstacle zone (orange, semi-transparent)
    6. Info panel (top-left)
    7. Control panel (bottom)
    8. Status bar (color-coded)
    """

    def __init__(self,
                 frame_width: int = 640,
                 frame_height: int = 480,
                 target_center_x_ratio: float = 0.5,
                 target_center_y_ratio: float = 0.45,
                 target_zone_w_ratio: float = 0.25,
                 target_zone_h_ratio: float = 0.20,
                 bbox_thickness: int = 2,
                 text_scale: float = 0.55,
                 text_thickness: int = 1):
        self.W = frame_width
        self.H = frame_height
        self.center_x = frame_width / 2
        self.center_y = frame_height / 2
        self.target_x = int(frame_width * target_center_x_ratio)
        self.target_y = int(frame_height * target_center_y_ratio)
        self.zone_w = int(frame_width * target_zone_w_ratio)
        self.zone_h = int(frame_height * target_zone_h_ratio)
        self.zone_x1 = self.target_x - self.zone_w // 2
        self.zone_y1 = self.target_y - self.zone_h // 2
        self.zone_x2 = self.target_x + self.zone_w // 2
        self.zone_y2 = self.target_y + self.zone_h // 2

        self.bbox_thickness = bbox_thickness
        self.text_scale = text_scale
        self.text_thickness = text_thickness

        self.colors = {
            'target_bbox': (0, 255, 0),      # Green - our target
            'other_bbox': (128, 128, 255),   # Light red - other persons
            'target_center': (0, 255, 0),
            'crosshair': (255, 255, 0),
            'target_zone': (255, 255, 0),
            'obstacle_zone': (0, 100, 255),
            'obstacle': (0, 0, 255),
            'panel_bg': (20, 20, 20),
            'panel_text': (255, 255, 255),
            'warning': (0, 165, 255),
            'error': (0, 0, 255),
            'success': (0, 255, 0),
            'info': (200, 200, 200),
        }

    def render(self, frame: np.ndarray,
               detections: List[dict],
               info: DisplayInfo,
               selected_track_id: Optional[int] = None) -> np.ndarray:
        """
        Render full overlay on frame.

        Args:
            frame: Input BGR frame
            detections: List of track dicts from tracker
            info: DisplayInfo dataclass with all values to show
            selected_track_id: ID of currently followed target

        Returns:
            Annotated frame
        """
        overlay = frame.copy()

        self._draw_target_zone(overlay)
        self._draw_crosshair(overlay)
        self._draw_detections(overlay, detections, selected_track_id)
        self._draw_info_panel(overlay, info)
        self._draw_control_panel(overlay, info)
        self._draw_status_bar(overlay, info)

        return overlay

    def _draw_target_zone(self, frame: np.ndarray):
        """Draw the target zone (center deadband rectangle)."""
        cv2.rectangle(
            frame,
            (self.zone_x1, self.zone_y1),
            (self.zone_x2, self.zone_y2),
            self.colors['target_zone'],
            1,
            lineType=cv2.LINE_AA,
        )

        cv2.drawMarker(
            frame,
            (self.target_x, self.target_y),
            self.colors['crosshair'],
            cv2.MARKER_CROSS,
            markerSize=15,
            thickness=1,
        )

        cv2.putText(
            frame, "TARGET",
            (self.zone_x1 + 2, self.zone_y1 + 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35,
            self.colors['target_zone'],
            1,
            lineType=cv2.LINE_AA,
        )

    def _draw_crosshair(self, frame: np.ndarray):
        """Draw center crosshair."""
        cv2.drawMarker(
            frame,
            (int(self.center_x), int(self.center_y)),
            (100, 100, 100),
            cv2.MARKER_CROSS,
            markerSize=20,
            thickness=1,
        )

    def _draw_detections(self, frame: np.ndarray,
                        detections: List[dict],
                        selected_track_id: Optional[int]):
        """Draw bounding boxes for all detections."""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            track_id = det.get('track_id')
            is_target = (track_id == selected_track_id)

            if is_target:
                color = self.colors['target_bbox']
                thick = self.bbox_thickness + 1
                label = f"ID:{track_id}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)

                label_size, _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(
                    frame,
                    (x1, y1 - label_size[1] - 6),
                    (x1 + label_size[0] + 6, y1),
                    color, -1
                )
                cv2.putText(
                    frame, label,
                    (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 1, lineType=cv2.LINE_AA
                )

                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                cv2.circle(frame, (cx, cy), 4, color, -1)

            else:
                color = self.colors['other_bbox']
                thick = self.bbox_thickness
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)

                if track_id is not None:
                    label = f"ID:{track_id}"
                    cv2.putText(
                        frame, label,
                        (x1, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        color, 1, lineType=cv2.LINE_AA
                    )

    def _draw_info_panel(self, frame: np.ndarray, info: DisplayInfo):
        """Draw top-left info panel."""
        panel_x, panel_y = 8, 8
        line_h = 16
        lines = []

        status_color = self.colors['success'] if info.target_visible else self.colors['warning']
        status_text = info.status_text

        lines.append((f"[{status_text}]", status_color))
        lines.append((f"FPS: {info.fps:.1f}", self.colors['panel_text']))

        if info.target_visible:
            lines.append((f"Dist: {info.distance:.2f}m", self.colors['panel_text']))
            lines.append((f"ID: {info.track_id}", self.colors['success']))
            lines.append((f"ErrX: {info.ex:.1f}", self.colors['panel_text']))
            lines.append((f"ErrY: {info.ey:.1f}", self.colors['panel_text']))
            if info.kalman_enabled:
                lines.append(("Kalman: ON", self.colors['info']))
        else:
            lines.append(("No Target", self.colors['warning']))

        if info.obstacle_detected:
            lines.append(("OBSTACLE!", self.colors['error']))

        if info.serial_connected:
            lines.append(("Serial: OK", self.colors['success']))
        else:
            lines.append(("Serial: OFF", self.colors['info']))

        panel_h = len(lines) * line_h + 10
        panel_w = 155

        cv2.rectangle(
            frame,
            (panel_x, panel_y),
            (panel_x + panel_w, panel_y + panel_h),
            self.colors['panel_bg'],
            -1,
        )
        cv2.rectangle(
            frame,
            (panel_x, panel_y),
            (panel_x + panel_w, panel_y + panel_h),
            (60, 60, 60),
            1,
        )

        for i, (text, color) in enumerate(lines):
            cv2.putText(
                frame, text,
                (panel_x + 6, panel_y + 14 + i * line_h),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38, color,
                self.text_thickness,
                lineType=cv2.LINE_AA,
            )

    def _draw_control_panel(self, frame: np.ndarray, info: DisplayInfo):
        """Draw bottom control data panel."""
        panel_h = 52
        panel_y = self.H - panel_h - 4
        panel_x = 8
        panel_w = 310

        cv2.rectangle(
            frame,
            (panel_x, panel_y),
            (panel_x + panel_w, panel_y + panel_h),
            self.colors['panel_bg'],
            -1,
        )
        cv2.rectangle(
            frame,
            (panel_x, panel_y),
            (panel_x + panel_w, panel_y + panel_h),
            (60, 60, 60),
            1,
        )

        row1 = f"vx:{info.vx:+.2f}  vy:{info.vy:+.2f}  omega:{info.omega:+.2f}"
        cv2.putText(
            frame, row1,
            (panel_x + 6, panel_y + 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38,
            self.colors['panel_text'],
            1, lineType=cv2.LINE_AA,
        )

        w1, w2, w3, w4 = info.wheel_speeds
        row2 = f"W1:{w1:+.1f}  W2:{w2:+.1f}  W3:{w3:+.1f}  W4:{w4:+.1f}"
        cv2.putText(
            frame, row2,
            (panel_x + 6, panel_y + 38),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38,
            self.colors['panel_text'],
            1, lineType=cv2.LINE_AA,
        )

    def _draw_status_bar(self, frame: np.ndarray, info: DisplayInfo):
        """Draw bottom status bar with controls guide."""
        bar_h = 20
        bar_y = self.H - bar_h
        bar_x = 330

        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (self.W - 8, self.H - 4),
            self.colors['panel_bg'],
            -1,
        )
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (self.W - 8, bar_y + bar_h),
            (60, 60, 60),
            1,
        )

        help_text = (
            "[N]earest  [L]argest  [F]irst  "
            "[D]eselect  [O]bstacle  [S]erial  "
            "[R]eset-PID  [Q]uit"
        )
        cv2.putText(
            frame, help_text,
            (bar_x + 6, bar_y + 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.32,
            self.colors['info'],
            1, lineType=cv2.LINE_AA,
        )

    def update_frame_size(self, width: int, height: int,
                         target_x_ratio: float = 0.5,
                         target_y_ratio: float = 0.45):
        """Update dimensions on camera resolution change."""
        self.W = width
        self.H = height
        self.center_x = width / 2
        self.center_y = height / 2
        self.target_x = int(width * target_x_ratio)
        self.target_y = int(height * target_y_ratio)
        self.zone_w = int(width * 0.25)
        self.zone_h = int(height * 0.20)
        self.zone_x1 = self.target_x - self.zone_w // 2
        self.zone_y1 = self.target_y - self.zone_h // 2
        self.zone_x2 = self.target_x + self.zone_w // 2
        self.zone_y2 = self.target_y + self.zone_h // 2
