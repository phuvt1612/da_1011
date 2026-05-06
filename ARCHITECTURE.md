# System Architecture - Person Following Robot

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         AUTONOMOUS PERSON-FOLLOWING ROBOT                   │
│                              Real-Time Control System                        │
└─────────────────────────────────────────────────────────────────────────────┘

 ┌──────────────────┐
 │   RGB CAMERA     │
 │  (USB/Webcam)    │
 └───────┬──────────┘
         │  cv2.VideoCapture (30 FPS)
         ▼
 ┌──────────────────────────────────────────────────────────────────────────┐
 │                        THREAD 1: Camera Capture                          │
 │  ┌────────────────────────────────────────────────────────────────────┐  │
 │  │  - Thread-safe frame buffer (Queue)                               │  │
 │  │  - Prefetch frames in background                                   │  │
 │  │  - Frame dropped if queue full (prevents lag)                      │  │
 │  └────────────────────────────────────────────────────────────────────┘  │
 └───────────────────────────────┬──────────────────────────────────────────┘
                                 │ SharedFrame
                                 ▼
 ┌──────────────────────────────────────────────────────────────────────────┐
 │                        THREAD 2: Main Processing                         │
 │                                                                          │
 │  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐              │
 │  │    YOLOv8n   │───▶│  ByteTrack   │───▶│  Selection   │              │
 │  │  (Detection) │    │ (Association)│    │   Handler    │              │
 │  └──────────────┘    └──────────────┘    └──────┬───────┘              │
 │                                                   │                       │
 │  ┌──────────────┐    ┌──────────────┐    ┌────────▼───────┐            │
 │  │  Distance    │◀───│   Control    │◀───│  Error Calc    │            │
 │  │ Estimator    │    │    Loop      │    │  (ex, ey, ea)  │            │
 │  └──────────────┘    └───────┬──────┘    └────────────────┘            │
 │                              │                                          │
 │                      ┌───────▼───────┐                                  │
 │                      │  PID x3      │                                  │
 │                      │  PIDs:       │                                  │
 │                      │  1. Pan/Tilt │                                  │
 │                      │  2. Distance │                                  │
 │                      │  3. Strafe   │                                  │
 │                      └───────┬───────┘                                  │
 │                              │ PID Output: vx, vy, omega                 │
 │                              ▼                                          │
 │  ┌──────────────────────────────────────────────────────────────────┐   │
 │  │                    MECANUM KINEMATICS                             │   │
 │  │                                                                  │   │
 │  │     w1 = vx - vy - (L+W)·ω        Front-Left  ◁─┤              │   │
 │  │     w2 = vx + vy + (L+W)·ω        Front-Right ├─▷              │   │
 │  │     w3 = vx + vy - (L+W)·ω        Rear-Right   ├─▷              │   │
 │  │     w4 = vx - vy + (L+W)·ω        Rear-Left    ◁─┤              │   │
 │  │                                                                  │   │
 │  │     Normalize → Scale → Clamp to MAX_SPEED                      │   │
 │  └──────────────────────────────────────────────────────────────────┘   │
 │                              │                                           │
 └──────────────────────────────┼───────────────────────────────────────────┘
                                │ Motor Commands: [w1, w2, w3, w4]
                    ┌────────────┴────────────┐
                    ▼                         ▼
        ┌──────────────────┐      ┌──────────────────────────┐
        │  Serial Comm     │      │   Obstacle Avoidance    │
        │  (Arduino/ESP32) │      │   (Camera-based rule)   │
        │  USB/UART        │      │   or Ultrasonic/LiDAR   │
        └──────────────────┘      └──────────────────────────┘

 ┌──────────────────────────────────────────────────────────────────────────┐
 │                        VISUALIZATION (Main Thread)                      │
 │                                                                          │
 │  - Live camera feed with OSD overlay                                    │
 │  - Bounding boxes + Track ID                                             │
 │  - Target zone (center box)                                              │
 │  - FPS, Distance, Velocity, Motor speeds                                 │
 │  - Status indicators                                                      │
 │  - Mouse click to select target                                          │
 └──────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                           COMPONENT DETAIL: PID CONTROLLER                 │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │  e(t) = setpoint - measured                                          │  │
│  │                                                                     │  │
│  │  P_term  = Kp × e(t)                                                │  │
│  │  I_term  = Ki × ∫e(t)dt  (anti-windup: clamp integral)             │  │
│  │  D_term  = Kd × de(t)/dt  (low-pass filter on derivative)           │  │
│  │                                                                     │  │
│  │  output = P_term + I_term + D_term                                  │  │
│  │                                                                     │  │
│  │  TUNED GAINS (starting values):                                     │  │
│  │    Pan/Pitch PID:  Kp=0.8, Ki=0.0, Kd=0.3                          │  │
│  │    Distance PID:    Kp=0.5, Ki=0.05, Kd=0.2                         │  │
│  │    Strafe PID:      Kp=0.6, Ki=0.0, Kd=0.2                          │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                        KINEMATIC MODEL (4WD Mecanum)                       │
│                                                                             │
│   Front of Robot                                                           │
│   ┌─────────────────────────────┐                                         │
│   │     w1 ○         ○ w2       │  ◁ Diagonal rollers (+45° front)        │
│   │       \       /             │  ◁ Diagonal rollers (-45° rear)         │
│   │        \     /              │                                         │
│   │         \   /               │  L = wheelbase_length  (wheel center    │
│   │          \ /                │      to center, front-back)              │
│   │          / \                │  W = wheelbase_width   (left-right)      │
│   │         /   \               │                                         │
│   │        /     \              │  Each wheel: v_i = vx·cos(θ)            │
│   │       /       \             │                 + vy·sin(θ)            │
│   │     w4 ○         ○ w3        │                 ± ω·(L+W)                │
│   └─────────────────────────────┘                                         │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Data Flow

```
Frame(n) ──▶ YOLO Inference ──▶ ByteTrack ──▶ Target Selection
                                                 │
                                    ┌────────────┴────────────┐
                                    │                         │
                              Manual Click            Auto (first/last)
                                    │                         │
                                    ▼                         ▼
                            Set as Target           Set as Target
                                    │                         │
              ┌─────────────────────┼─────────────────────┐   │
              │                     │                     │   │
              ▼                     ▼                     ▼   │
         cx, cy, area         ex = cx-cx_frame      distance
              │                ey = cy-cy_frame          │
              │                ea = desired-area          │
              ▼                     │                     ▼   │
       Kalman Filter ◀──────────────┴──────────────▶ PID_Dist
              │                                         │
              │                                         │
              └─────────────────┬───────────────────────┘
                                │
                                ▼
                         vx, vy, ω
                                │
                                ▼
                    Mecanum Kinematics
                                │
                                ▼
                    [w1, w2, w3, w4]
                                │
                                ▼
                    ┌───────────┴───────────┐
                    ▼                       ▼
              Serial Send              Obstacle Check
              to Motors               (override if needed)
```

## Module Structure

```
person_following_robot/
├── config.py              # All hyperparameters
├── models/
│   ├── detector.py        # YOLO detection wrapper
│   ├── tracker.py         # ByteTrack integration
│   └── kalman_filter.py   # Kalman filter for smooth tracking
├── control/
│   ├── pid_controller.py # PID controller class
│   ├── control_loop.py   # Main control loop
│   └── mecanum.py        # Mecanum kinematics
├── perception/
│   ├── distance.py        # Monocular depth estimation
│   └── obstacle.py       # Obstacle detection & avoidance
├── hardware/
│   └── serial_comm.py     # Arduino/ESP32 serial communication
├── camera_capture/
│   ├── __init__.py
│   └── camera_thread.py  # Dedicated camera capture thread
├── ui/
│   └── overlay.py         # Visualization and OSD rendering
├── main.py                # Entry point
├── requirements.txt
└── README.md
```
