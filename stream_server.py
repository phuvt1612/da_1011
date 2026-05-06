# =============================================================================
# MJPEG HTTP STREAM SERVER - Live video preview in browser
# =============================================================================

import socket
import threading
import struct
import hashlib
import os
import time


class StreamServer:
    """
    Single-threaded MJPEG-over-HTTP streamer for live preview.
    Opens a browser tab at http://localhost:PORT so the user can see
    the camera feed + overlay in real-time.

    Usage:
        server = StreamServer(port=8765)
        server.start()
        # Open http://localhost:8765 in a browser
        server.set_frame(annotated_frame)
    """

    BOUNDARY = b'--frame'

    def __init__(self, port: int = 8765):
        self.port = port
        self._frame: bytes = b''
        self._running = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._clients = 0

    def set_frame(self, frame_bytes: bytes):
        """Set the current JPEG frame to broadcast."""
        with self._lock:
            self._frame = frame_bytes

    @property
    def client_count(self) -> int:
        return self._clients

    def start(self):
        """Start the HTTP server in a background thread."""
        self._running = True
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        print(f"[Stream] Browser preview: http://localhost:{self.port}")

    def stop(self):
        self._running = False

    def _serve(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('0.0.0.0', self.port))
        sock.listen(10)
        sock.settimeout(1.0)
        print(f"[Stream] MJPEG server listening on port {self.port}")

        while self._running:
            try:
                conn, addr = sock.accept()
                threading.Thread(target=self._handle, args=(conn,), daemon=True).start()
            except socket.timeout:
                continue
            except Exception:
                break

        sock.close()

    def _handle(self, conn: socket.socket):
        """Handle one HTTP client connection."""
        try:
            request = conn.recv(4096).decode('utf-8', errors='ignore')
            if not request:
                return

            if 'GET / ' in request or 'GET /stream' in request:
                self._send_multipart(conn)
            elif 'GET /status' in request:
                conn.send(b'HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\r\n')
                conn.send(f'clients={self._clients}'.encode())
            else:
                conn.send(b'HTTP/1.1 404 Not Found\r\n\r\n')
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _send_multipart(self, conn: socket.socket):
        """Stream MJPEG to the client until they disconnect."""
        self._clients += 1
        try:
            header = (
                b'HTTP/1.1 200 OK\r\n'
                b'Content-Type: multipart/x-mixed-replace; boundary=frame\r\n'
                b'Cache-Control: no-cache, no-store\r\n'
                b'Pragma: no-cache\r\n'
                b'\r\n'
            )
            conn.sendall(header)
            conn.settimeout(60.0)

            while self._running:
                with self._lock:
                    frame = self._frame

                if frame:
                    header = (
                        b'--frame\r\n'
                        b'Content-Type: image/jpeg\r\n'
                        b'Content-Length: ' + str(len(frame)).encode() + b'\r\n\r\n'
                    )
                    try:
                        conn.sendall(header + frame + b'\r\n')
                    except (socket.timeout, BrokenPipeError, ConnectionResetError):
                        break
                else:
                    time.sleep(0.03)
        except Exception:
            pass
        finally:
            self._clients -= 1
            try:
                conn.close()
            except Exception:
                pass
