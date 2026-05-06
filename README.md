# Person Following Robot - YOLOv8 + ByteTrack + Mecanum

Hệ thống robot tự hành bám theo người với camera RGB, sử dụng YOLOv8n detection, ByteTrack tracking, PID control, và 4 bánh Mecanum.

---

## Table of Contents

1. [Kiến trúc hệ thống](#1-kiến-trúc-hệ-thống)
2. [Cài đặt](#2-cài-đặt)
3. [Hướng dẫn chạy](#3-hướng-dẫn-chạy)
4. [Mô tả từng module](#4-mô-tả-từng-module)
5. [Tối ưu FPS cho Raspberry Pi / Jetson Nano](#5-tối-ưu-fps-cho-raspberry-pi--jetson-nano)
6. [Calibration](#6-calibration)
7. [Hardware Wiring](#7-hardware-wiring)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Kiến trúc hệ thống

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         AUTONOMOUS PERSON-FOLLOWING ROBOT                │
│                              Real-Time Control System                    │
└─────────────────────────────────────────────────────────────────────────┘

  Camera Thread (FPS=30)        Main Processing Thread
  ┌──────────────────┐          ┌────────────────────────────────────────┐
  │                  │          │                                        │
  │  cv2.VideoCapture│──────────▶│  1. YOLOv8n Detection (person class) │
  │  (daemon thread) │          │                    │                   │
  │                  │          │                    ▼                   │
  │  Queue [size=2]  │          │  2. ByteTrack Association              │
  │  Latest frame    │          │                    │                   │
  │  always ready    │          │                    ▼                   │
  └──────────────────┘          │  3. Kalman Filter (smooth)            │
                                │                    │                   │
                                │                    ▼                   │
                                │  4. Distance Estimation (monocular)    │
                                │                    │                   │
                                │         ┌──────────┴──────────┐        │
                                │         │                     │        │
                                │         ▼                     ▼        │
                                │  ┌──────────────┐    ┌──────────────┐ │
                                │  │ PID Pan/Tilt │    │ PID Distance │ │
                                │  │  (ex, ey)   │    │   (area)     │ │
                                │  └──────┬───────┘    └──────┬───────┘ │
                                │         │                     │        │
                                │         └──────────┬──────────┘        │
                                │                    ▼                   │
                                │         ┌──────────────────┐          │
                                │         │ Mecanum Kinematic │          │
                                │         │ w1,w2,w3,w4 = f(vx,vy,ω)│   │
                                │         └────────┬─────────┘          │
                                │                  │                     │
                                │     ┌────────────┴────────────┐       │
                                │     ▼                         ▼       │
                                │  Serial → Arduino         Obstacle     │
                                │  Motor PWM               Override      │
                                │                                        │
                                └────────────────────────────────────────┘
```

---

## 2. Cài đặt

### 2.1 Yêu cầu

- Python 3.9+
- Camera: USB webcam hoặc Raspberry Pi Camera
- Arduino/ESP32 + 4 motor drivers (tuỳ chọn)
- RAM: 4GB minimum (GPU inference cần GPU có >= 2GB VRAM)

### 2.2 Cài đặt Dependencies

```bash
cd robot_follower
pip install -r requirements.txt
```

Hoặc cài riêng lẻ:

```bash
pip install ultralytics>=8.0.0 opencv-python>=4.8.0 numpy>=1.24.0 pyserial>=3.5
```

### 2.3 Tải YOLO Model

Mô hình sẽ được tự động tải khi chạy lần đầu. Hoặc tải trước:

```bash
# YOLOv8n (nhanh nhất, chính xác thấp nhất)
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

# YOLOv11n (mới hơn, cân bằng hơn)
python -c "from ultralytics import YOLO; YOLO('yolov11n.pt')"

# YOLOv8s (nhỉnh hơn n, chậm hơn chút)
python -c "from ultralytics import YOLO; YOLO('yolov8s.pt')"
```

---

## 3. Hướng dẫn chạy

### 3.1 Chạy không có hardware (chỉ demo)

```bash
python main.py
```

### 3.2 Chạy với Arduino

1. **Nạp Arduino sketch** (xem `hardware/serial_comm.py`):
   - Mở Arduino IDE
   - Copy nội dung `ARDUINO_SKETCH` trong `hardware/serial_comm.py`
   - Upload lên Arduino
   - Kiểm tra COM port trong Device Manager (VD: COM3)

2. **Sửa cấu hình** trong `config.py`:
   ```python
   SERIAL = {
       'enabled': True,
       'port': 'COM3',  # Đổi COM3 thành port của bạn
       'baudrate': 115200,
       ...
   }
   ```

3. **Chạy**:
   ```bash
   python main.py
   ```

### 3.3 Điều khiển

| Phím | Chức năng |
|------|-----------|
| **Click chuột** | Chọn người cần bám (click vào bounding box) |
| `N` | Tự động chọn người gần nhất |
| `L` | Tự động chọn người lớn nhất |
| `F` | Chọn người đầu tiên |
| `D` | Bỏ chọn target |
| `O` | Bật/tắt tránh vật cản |
| `S` | Bật/tắt serial communication |
| `R` | Reset PID controllers |
| `Q` / `ESC` | Thoát |

---

## 4. Mô tả từng module

### 4.1 Detection + Tracking (`models/`)

**`detector.py`** - YOLOv8n wrapper:
- Chỉ detect class "person" (COCO class ID = 0)
- NMS để loại bỏ overlapping boxes
- Trả về list detection dicts

**`tracker.py`** - ByteTrack integration:
- Gán ID duy nhất cho mỗi người
- Theo dõi liên tục qua các frame
- Tính velocity (vx, vy) từ lịch sử vị trí
- API: `update(frame, detections)` → tracks với track_id

**`kalman_filter.py`**:
- 1D Kalman filter cho cx, cy, distance, area
- Làm mượt measurements, giảm jitter
- State: [position, velocity] × 4 dimensions

### 4.2 Control (`control/`)

**`pid_controller.py`** - Discrete PID:
- P term: proportional to error
- I term: integral (với anti-windup clamp)
- D term: derivative với low-pass filter
- Clamp output

**`mecanum.py`** - Inverse kinematics:
```python
w1 = (vx - vy - (L+W)*omega) / R   # Front-Left
w2 = (vx + vy + (L+W)*omega) / R   # Front-Right
w3 = (vx + vy - (L+W)*omega) / R   # Rear-Right
w4 = (vx - vy + (L+W)*omega) / R   # Rear-Left
```
- Normalize: scale all wheels proportionally
- Clamp: never exceed max wheel speed

**`control_loop.py`** - Orchestrator:
- Tính errors: ex, ey, area_error
- 4 PID controllers: pan, tilt, distance, strafe
- Output: (vx, vy, omega) → Mecanum → wheel speeds

### 4.3 Perception (`perception/`)

**`distance.py`** - Monocular depth:
```python
D = (focal_length * person_height) / bbox_height
```

**`obstacle.py`** - Avoidance:
- Check lower-center of frame for non-target objects
- Override velocities if obstacle too close

### 4.4 Hardware (`hardware/`)

**`serial_comm.py`**:
- Gửi: `"w1,w2,w3,w4,obstacle_flag\n"`
- Auto-detect Arduino port
- Non-blocking send (50ms minimum interval)

### 4.5 Threading (`threading/`)

**`camera_thread.py`**:
- Dedicated daemon thread for cv2.VideoCapture
- Small queue (size=2) ensures latest frame
- Drops old frames if main loop is slow
- Reports actual FPS

### 4.6 UI (`ui/`)

**`overlay.py`**:
- Bounding boxes (green=target, blue=others)
- Target zone rectangle
- Info panel (FPS, distance, errors)
- Control panel (velocities, wheel speeds)
- Keyboard help bar

---

## 5. Tối ưu FPS cho Raspberry Pi / Jetson Nano

### 5.1 So sánh hiệu năng (tham khảo)

| Model | mAP (COCO) | Inference (GPU) | Inference (CPU) | Đề xuất |
|-------|-----------|----------------|----------------|---------|
| YOLOv8n | 37.4% | ~2ms | ~15ms | **Pi 3/4, Jetson Nano** |
| YOLOv11n | 39.6% | ~1.8ms | ~13ms | **Pi 4, Jetson Nano** |
| YOLOv8s | 44.9% | ~4ms | ~30ms | Jetson Xavier |
| YOLOv8m | 50.2% | ~8ms | ~70ms | Desktop GPU only |

### 5.2 Raspberry Pi 4 / 3 Optimization Checklist

```python
# Trong config.py:

# 1. Dùng YOLOv8n hoặc YOLOv11n (nano)
DETECTION = {
    'model_name': 'yolov8n.pt',  # Hoặc 'yolov11n.pt'
    'device': 'cpu',
    'conf_threshold': 0.6,       # Tăng conf để giảm detections
    'iou_threshold': 0.4,
}

# 2. Giảm resolution
CAMERA = {
    'width': 320,    # Thay vì 640
    'height': 240,   # Thay vì 480
    'fps': 15,       # Thay vì 30
    'buffer_size': 1,
}

# 3. Skip frames
PERFORMANCE = {
    'skip_frames': 1,  # Xử lý mỗi 2 frame → tăng FPS lên gấp đôi
}

# 4. Tăng NMS threshold để loại bỏ nhanh hơn
DETECTION['iou_threshold'] = 0.5
```

### 5.3 Jetson Nano Optimization

```python
# Trong config.py:

DETECTION = {
    'model_name': 'yolov8n.pt',   # Hoặc yolov11n.pt
    'device': 'cuda',             # Quan trọng! Dùng GPU
    'conf_threshold': 0.5,
}

CAMERA = {
    'width': 640,
    'height': 480,
    'fps': 20,       # 20 FPS đủ mượt cho robot
    'buffer_size': 1,
}

PERFORMANCE = {
    'skip_frames': 0,
    'use_half_precision': True,  # TensorRT FP16
}
```

Thêm vào trước khi chạy trên Jetson:

```bash
# Cài TensorRT (Jetson đã có sẵn)
# Export YOLO sang TensorRT:
pip install onnxruntime-gpu
python -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.export(format='engine', imgsz=640)
"
```

### 5.4 General Speed Tips

1. **Resize frame trước inference** (thay vì trong YOLO):
   ```python
   # Trong main.py, process_frame():
   small = cv2.resize(frame, (320, 240))
   detections = self.detector.detect(small)
   # Scale bounding boxes lên để vẽ
   ```

2. **Batch processing** (nếu FPS quá thấp):
   - YOLO inference thường là bottleneck
   - Batch size > 1 không giúp nhiều với video (latency tăng)

3. **OpenCV optimizations**:
   ```python
   cv2.setNumThreads(4)  # Giới hạn OpenMP threads
   ```

4. **Camera tuning**:
   ```python
   # Thử các backend khác nhau
   cv2.VideoCapture(0, cv2.CAP_V4L2)  # Linux
   cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows
   cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)  # macOS
   ```

### 5.5 Expected FPS

| Platform | Resolution | Model | Expected FPS |
|----------|-----------|-------|-------------|
| Desktop (RTX 3060) | 640×480 | YOLOv8n | 60-90 FPS |
| Desktop (CPU i5) | 640×480 | YOLOv8n | 25-40 FPS |
| Jetson Nano | 640×480 | YOLOv8n | 15-25 FPS |
| Jetson Nano | 320×240 | YOLOv8n | 25-40 FPS |
| Raspberry Pi 4 | 320×240 | YOLOv8n | 8-15 FPS |
| Raspberry Pi 3 | 320×240 | YOLOv8n | 3-6 FPS |

---

## 6. Calibration

### 6.1 Focal Length (DEPTH)

1. Đứng cách camera 2m
2. Đo chiều cao bounding box (pixels)
3. Tính: `focal_length = distance * bbox_height / person_height`
4. Cập nhật `config.py`:

```python
DEPTH = {
    'focal_length_px': 480.0,  # Thay bằng giá trị tính được
    'person_height_m': 1.70,
}
```

### 6.2 PID Tuning

Bắt đầu với giá trị mặc định, sau đó chỉnh:

| Tham số | Quá chậm | Quá nhanh | Điều chỉnh |
|---------|---------|----------|-----------|
| Kp quá thấp | Robot không theo kịp | - | Tăng Kp |
| Kp quá cao | - | Dao động, overshoot | Giảm Kp |
| Ki quá thấp | Sai số tích lũy không được bù | - | Tăng Ki |
| Ki quá cao | - | Windup, overshoot | Giảm Ki |
| Kd quá thấp | Dao động không damping | - | Tăng Kd |
| Kd quá cao | - | Nhiễu với measurement | Giảm Kd |

### 6.3 Target Zone

```python
TARGET_ZONE = {
    'center_tolerance_x': 40,   # Pixels - deadband rộng hơn = ít adjust hơn
    'center_tolerance_y': 30,
    'area_tolerance_pct': 0.10,  # 10% deadband cho khoảng cách
}
```

---

## 7. Hardware Wiring

### 7.1 Mecanum Wheel Robot Layout (Top-Down)

```
                    FORWARD (Xu)
                      ┌──────────────────────────┐
                      │    w1 ○────────○ w2      │
                      │      \\      /            │
                      │       \\  X  /            │
         Yin ◀────────┼──────── X ────────▶ Yout  │
                      │       /  X  \\            │
                      │      /      \\            │
                      │    w4 ○────────○ w3      │
                      └──────────────────────────┘

L = wheelbase length (front-back) / 2
W = wheelbase width (left-right) / 2
```

### 7.2 Motor Driver Connection

| Arduino Pin | Chức năng | Motor Driver |
|------------|----------|-------------|
| D3 (PWM) | Motor 1 Speed | ENA |
| D2 | Motor 1 Dir A | IN1 |
| D4 | Motor 1 Dir B | IN2 |
| D5 (PWM) | Motor 2 Speed | ENB |
| D6 | Motor 2 Dir A | IN3 |
| D7 | Motor 2 Dir B | IN4 |
| D9 (PWM) | Motor 3 Speed | ENC |
| D8 | Motor 3 Dir A | IN5 |
| D10 | Motor 3 Dir B | IN6 |
| D11 (PWM) | Motor 4 Speed | END |
| D12 | Motor 4 Dir A | IN7 |
| D13 | Motor 4 Dir B | IN8 |

### 7.3 Serial Protocol

Python gửi: `w1,w2,w3,w4,obstacle\n`

VD: `"3.450,-2.100,3.380,-2.200,0\n"`

Arduino nhận và điều khiển PWM.

---

## 8. Troubleshooting

### Lỗi thường gặp

**Q: Camera không mở được**
```
[Camera] Failed to open camera 0
```
→ Thử camera_index khác: `CameraThread(camera_index=1)`
→ Kiểm tra camera có đang bị used bởi app khác không

**Q: YOLO không detect gì**
→ Tăng `conf_threshold` trong config
→ Kiểm tra ánh sáng đủ
→ Thử model khác: `'yolov11n.pt'`

**Q: Robot không di chuyển**
→ Kiểm tra serial port đúng
→ Verify Arduino đã nạp sketch
→ Kiểm tra motor drivers có nguồn

**Q: FPS quá thấp**
→ Xem Section 5 (tối ưu)
→ Giảm resolution camera
→ Dùng model nhẹ hơn

**Q: Robot dao động / overshoot**
→ Giảm Kp trong config
→ Tăng Kd
→ Tăng `TARGET_ZONE['center_tolerance_x']`

---

## File Structure

```
robot_follower/
├── config.py              # All hyperparameters
├── main.py                # Entry point
├── requirements.txt
├── README.md
├── ARCHITECTURE.md        # Detailed architecture diagrams
├── models/
│   ├── __init__.py
│   ├── detector.py        # YOLO detection
│   ├── tracker.py         # ByteTrack
│   └── kalman_filter.py   # Kalman smoothing
├── control/
│   ├── __init__.py
│   ├── pid_controller.py   # PID
│   ├── mecanum.py          # Mecanum kinematics
│   └── control_loop.py    # Main controller
├── perception/
│   ├── __init__.py
│   ├── distance.py         # Monocular depth
│   └── obstacle.py        # Obstacle avoidance
├── hardware/
│   └── serial_comm.py      # Arduino serial + Arduino sketch
└── camera_capture/
    └── camera_thread.py    # Camera capture thread
```

## License

MIT - Free to use and modify.
