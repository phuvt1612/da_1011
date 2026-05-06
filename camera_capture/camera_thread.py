# =============================================================================
# CAMERA THREAD - Thread-safe camera capture with minimal latency
# =============================================================================

import time
import queue
import threading
import platform
import numpy as np
import cv2
from typing import Optional, Tuple


class CameraThread:
    """
    Dedicated thread for camera capture.
    Uses a small ring buffer to ensure we always get the latest frame.

    Why a separate thread?
    - cv2.VideoCapture.read() is a blocking call that takes ~33ms at 30 FPS
    - If we read in the main loop, we lose 33ms per frame to I/O wait
    - With a dedicated thread, the camera constantly fills a buffer
    - Main loop just pops the latest frame → minimal latency

    Key design choices:
    - Queue size = 2 (small!) to always get fresh frames
    - get_frame() drops old frames if queue is full
    - No frame dropping in the thread itself
    """

    def __init__(self,
                 camera_index: int = 0,
                 width: int = 640,
                 height: int = 480,
                 fps: int = 30,
                 buffer_size: int = 2):
        """
        Args:
            camera_index: Camera device index (0 = default webcam)
            width: Frame width
            height: Frame height
            fps: Target FPS
            buffer_size: Frame buffer size (keep small, 2 is ideal)
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.buffer_size = buffer_size

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._queue: queue.Queue = queue.Queue(maxsize=buffer_size)
        self._running = False
        self._frame_count = 0
        self._dropped_frames = 0
        self._lock = threading.Lock()

        self._frame: Optional[np.ndarray] = None
        self._frame_timestamp: float = 0.0
        self._actual_fps: float = 0.0
        self._fps_start_time: float = time.time()
        self._fps_frame_count: int = 0

    def start(self) -> bool:
        """Start the camera capture thread."""
        system = platform.system()
        if system == 'Linux':
            if cv2.getBackendName(cv2.CAP_V4L2) == 'V4L2':
                self._cap = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)
        elif system == 'Windows':
            for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
                self._cap = cv2.VideoCapture(self.camera_index, backend)
                if self._cap.isOpened():
                    break
        else:
            self._cap = cv2.VideoCapture(self.camera_index)

        if not self._cap.isOpened():
            print(f"[Camera] Failed to open camera {self.camera_index}")
            return False

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = int(self._cap.get(cv2.CAP_PROP_FPS))
        print(f"[Camera] Opened: {actual_w}x{actual_h} @ {actual_fps} FPS")

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

        return True

    def _capture_loop(self):
        """Background thread: continuously grab frames."""
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                break

            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            self._frame_count += 1
            now = time.time()

            if self._queue.full():
                try:
                    self._queue.get_nowait()
                    self._dropped_frames += 1
                except queue.Empty:
                    pass

            try:
                self._queue.put_nowait((frame, now))
            except queue.Full:
                pass

            self._fps_frame_count += 1
            elapsed = now - self._fps_start_time
            if elapsed >= 1.0:
                self._actual_fps = self._fps_frame_count / elapsed
                self._fps_frame_count = 0
                self._fps_start_time = now

    def get_frame(self) -> Tuple[Optional[np.ndarray], float]:
        """
        Get the latest frame (non-blocking).

        Returns:
            (frame, timestamp) or (None, 0.0) if no new frame
        """
        try:
            frame, timestamp = self._queue.get_nowait()
            self._frame = frame
            self._frame_timestamp = timestamp
            return frame, timestamp
        except queue.Empty:
            return self._frame, self._frame_timestamp

    def get_latest_frame(self, timeout: float = 0.1) -> Tuple[Optional[np.ndarray], float]:
        """
        Get latest frame with optional timeout.

        Returns:
            (frame, timestamp)
        """
        try:
            while True:
                frame, timestamp = self._queue.get(timeout=timeout)
                self._frame = frame
                self._frame_timestamp = timestamp
        except queue.Empty:
            pass

        return self._frame, self._frame_timestamp

    def stop(self):
        """Stop the capture thread and release resources."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()
            self._cap = None
        print(f"[Camera] Stopped. Frames captured: {self._frame_count}, "
              f"Dropped: {self._dropped_frames}")

    def get_stats(self) -> dict:
        """Return camera statistics."""
        return {
            'fps': self._actual_fps,
            'frames_captured': self._frame_count,
            'frames_dropped': self._dropped_frames,
            'drop_rate': (self._dropped_frames / max(1, self._frame_count)) * 100,
            'queue_size': self._queue.qsize(),
        }

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
