#!/bin/bash
# =============================================================================
# Raspberry Pi 4 - Person Following Robot Setup & Launch Script
# =============================================================================

set -e

echo "=============================================="
echo "  Person Following Robot - Pi 4 Setup"
echo "=============================================="

# ---- 1. Detect platform ----
MODEL=$(cat /proc/device-tree/model 2>/dev/null || echo "Unknown")
echo "Detected: $MODEL"

# ---- 2. System setup ----
echo ""
echo "[1/5] System setup..."

if command -v apt-get &> /dev/null; then
    # Update packages
    sudo apt-get update -qq

    # Install system dependencies
    sudo apt-get install -y -qq \
        libopencv-dev \
        python3-pip \
        python3-venv \
        python3-opencv \
        libraspberrypi0 \
        libraspberrypi-bin \
        libv4l-dev \
        v4l-utils \
        libserialport0 \
        libserialport-dev \
        2>/dev/null || true

    # Enable camera (for Pi Camera Module)
    if grep -q "^start_x=1" /boot/config.txt 2>/dev/null; then
        echo "  Camera already enabled in config.txt"
    else
        echo "  Note: Enable Pi Camera in raspi-config if using CSI camera"
    fi
fi

# ---- 3. Virtual environment ----
echo ""
echo "[2/5] Setting up Python environment..."

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/venv"

if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
    echo "  Created virtual environment at $VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

# Upgrade pip
pip install --upgrade pip -q

# Install dependencies
echo ""
echo "[3/5] Installing Python packages..."
pip install -r "$SCRIPT_DIR/requirements.txt" -q

# ---- 4. Download YOLO model ----
echo ""
echo "[4/5] Downloading YOLO model (first run)..."
python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt'); print('  Model ready!')" 2>/dev/null || echo "  Model download deferred to first run"

# ---- 5. Pre-warm ----
echo ""
echo "[5/5] Warming up model (one-time)..."
python3 -c "
import sys
sys.path.insert(0, '$SCRIPT_DIR')
from config import DETECTION
from models.detector import PersonDetector
print('  Loading YOLO model...')
detector = PersonDetector(
    model_name=DETECTION['model_name'],
    conf_threshold=DETECTION['conf_threshold'],
    device=DETECTION['device'],
)
print('  Model loaded successfully!')
" 2>/dev/null || echo "  Warmup skipped (run main.py to verify)"

echo ""
echo "=============================================="
echo "  Setup complete!"
echo "=============================================="
echo ""
echo "To run the robot:"
echo "  source $VENV_DIR/bin/activate"
echo "  cd $SCRIPT_DIR"
echo "  python main.py"
echo ""
echo "Optional: enable VNC for headless viewing:"
echo "  sudo raspi-config"
echo "  # Navigate to: Interface Options > VNC > Yes"
echo ""
