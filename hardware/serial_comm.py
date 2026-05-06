# =============================================================================
# SERIAL COMMUNICATION - Arduino / ESP32 motor control
# =============================================================================

import time
import struct
import numpy as np
from typing import List, Optional, Tuple
import serial
import serial.tools.list_ports


class SerialMotorController:
    """
    Serial communication with Arduino/ESP32 for motor control.

    Protocol:
    - Send: "w1,w2,w3,w4,obstacle\\n" (comma-separated wheel speeds + obstacle flag)
    - Arduino receives and writes to motor drivers (PWM signals)
    - Optional: Arduino can send back sensor data (ultrasonic, IMU, etc.)

    Wiring (Arduino):
    - Motor driver (L298N / BTS7960 / DRV8833): 4 PWM pins + 4 direction pins
    - Ultrasonic sensors: HC-SR04 on digital pins
    - IMU: MPU6050 on I2C

    Arduino code example is included in comments below.
    """

    def __init__(self,
                 port: str = 'COM3',
                 baudrate: int = 115200,
                 timeout: float = 1.0,
                 enabled: bool = True,
                 command_format: str = 'w1,w2,w3,w4,obstacle'):
        """
        Args:
            port: Serial port (use 'AUTO' to auto-detect)
            baudrate: Communication speed
            timeout: Read timeout (seconds)
            enabled: Whether to actually send commands
            command_format: Format string for motor commands
        """
        self.port_name = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.enabled = enabled
        self.command_format = command_format

        self.ser: Optional[serial.Serial] = None
        self._connected = False
        self._last_send_time = 0.0
        self._min_send_interval = 0.05  # 50ms = max 20 Hz command rate

        if self.enabled:
            self.connect(port)

    def connect(self, port: str = 'COM3') -> bool:
        """
        Connect to serial port. Use 'AUTO' to scan for available ports.

        Returns:
            True if connected successfully
        """
        if not self.enabled:
            return False

        if port == 'AUTO':
            port = self._auto_detect_port()
            if port is None:
                print("[Serial] No Arduino port detected.")
                return False

        try:
            self.ser = serial.Serial(
                port=port,
                baudrate=self.baudrate,
                timeout=self.timeout,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
            )
            time.sleep(0.5)
            self._connected = True
            self.port_name = port
            print(f"[Serial] Connected on {port}")
            return True
        except serial.SerialException as e:
            print(f"[Serial] Connection failed: {e}")
            self._connected = False
            return False

    def _auto_detect_port(self) -> Optional[str]:
        """Scan for an Arduino or ESP32 device."""
        ports = serial.tools.list_ports.comports()
        for p in ports:
            desc = p.description.lower()
            if any(kw in desc for kw in ['arduino', 'ch340', 'cp210', 'ftdi', 'usb serial']):
                return p.device
        if ports:
            return ports[0].device
        return None

    def send_wheel_speeds(self, wheel_speeds: List[float],
                         obstacle_flag: int = 0) -> bool:
        """
        Send wheel speeds to Arduino.

        Args:
            wheel_speeds: List [w1, w2, w3, w4] in rad/s
            obstacle_flag: 0 = normal, 1 = obstacle detected (Arduino should stop)

        Returns:
            True if sent successfully
        """
        if not self._connected or not self.enabled:
            return False

        now = time.time()
        if now - self._last_send_time < self._min_send_interval:
            return False
        self._last_send_time = now

        try:
            w1, w2, w3, w4 = wheel_speeds

            if self.command_format == 'w1,w2,w3,w4,obstacle':
                command = f"{w1:.3f},{w2:.3f},{w3:.3f},{w4:.3f},{obstacle_flag}\n"
            else:
                command = self.command_format.format(
                    w1=w1, w2=w2, w3=w3, w4=w4, obstacle=obstacle_flag
                ) + '\n'

            self.ser.write(command.encode('utf-8'))
            return True
        except (serial.SerialException, OSError) as e:
            print(f"[Serial] Send error: {e}")
            self._connected = False
            return False

    def read_sensors(self) -> Optional[dict]:
        """
        Read sensor data from Arduino (if implemented).

        Expected Arduino response format:
        "d1,d2,d3,d4,ultrasonic1,ultrasonic2,ultrasonic3,ultrasonic4\\n"

        Returns:
            Dict with sensor readings or None
        """
        if not self._connected:
            return None

        try:
            if self.ser.in_waiting > 0:
                line = self.ser.readline().decode('utf-8').strip()
                parts = line.split(',')
                if len(parts) >= 4:
                    return {
                        'w1_feedback': float(parts[0]),
                        'w2_feedback': float(parts[1]),
                        'w3_feedback': float(parts[2]),
                        'w4_feedback': float(parts[3]),
                        'ultrasonic': [float(x) for x in parts[4:8]] if len(parts) >= 8 else [],
                    }
        except (serial.SerialException, ValueError, UnicodeDecodeError):
            pass

        return None

    def disconnect(self):
        """Close serial connection."""
        if self.ser and self.ser.is_open:
            self.ser.close()
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def __del__(self):
        self.disconnect()


# =============================================================================
# ARDUINO SKETCH (for reference - paste into Arduino IDE)
# =============================================================================
ARDUINO_SKETCH = '''
/*
 * Mecanum Robot Motor Controller
 * Receives wheel speed commands via Serial: "w1,w2,w3,w4,obstacle\\n"
 * Writes PWM signals to motor drivers
 *
 * Pin Layout (Arduino Uno/Nano):
 *   Motor 1 (Front-Left):  ENA=3, IN1=2, IN2=4
 *   Motor 2 (Front-Right): ENB=5, IN3=6, IN4=7
 *   Motor 3 (Rear-Right):  ENC=9, IN5=8, IN6=10
 *   Motor 4 (Rear-Left):   END=11, IN7=12, IN8=13
 *
 * Pin Layout (Arduino Mega / ESP32 alternative):
 *   Motor 1: ENA=2,  IN1=3,  IN2=4
 *   Motor 2: ENB=5,  IN3=6,  IN4=7
 *   Motor 3: ENC=8,  IN5=9,  IN6=10
 *   Motor 4: END=11, IN7=12, IN8=13
 */

#define ENA 3    // Motor 1 PWM
#define IN1 2
#define IN2 4
#define ENB 5    // Motor 2 PWM
#define IN3 6
#define IN4 7
#define ENC 9    // Motor 3 PWM
#define IN5 8
#define IN6 10
#define ENC2 11  // Motor 4 PWM (END)
#define IN7 12
#define IN8 13

// Optional: HC-SR04 Ultrasonic sensors
#define TRIG1 22
#define ECHO1 23
#define TRIG2 24
#define ECHO2 25
#define TRIG3 26
#define ECHO3 27
#define TRIG4 28
#define ECHO4 29

float targetSpeeds[4] = {0, 0, 0, 0};
bool obstacle = false;

void setup() {
    Serial.begin(115200);

    pinMode(ENA, OUTPUT);
    pinMode(IN1, OUTPUT);
    pinMode(IN2, OUTPUT);
    pinMode(ENB, OUTPUT);
    pinMode(IN3, OUTPUT);
    pinMode(IN4, OUTPUT);
    pinMode(ENC, OUTPUT);
    pinMode(IN5, OUTPUT);
    pinMode(IN6, OUTPUT);
    pinMode(ENC2, OUTPUT);
    pinMode(IN7, OUTPUT);
    pinMode(IN8, OUTPUT);

    pinMode(TRIG1, OUTPUT);
    pinMode(ECHO1, INPUT);
    pinMode(TRIG2, OUTPUT);
    pinMode(ECHO2, INPUT);
    pinMode(TRIG3, OUTPUT);
    pinMode(ECHO3, INPUT);
    pinMode(TRIG4, OUTPUT);
    pinMode(ECHO4, INPUT);
}

void loop() {
    if (Serial.available() > 0) {
        String data = Serial.readStringUntil('\\n');
        parseCommand(data);
    }

    driveMotors();

    // Uncomment to send sensor data back:
    // sendSensorData();
}

void parseCommand(String cmd) {
    int idx = 0;
    int values[5] = {0, 0, 0, 0, 0};
    char* token = strtok((char*)cmd.c_str(), ",");
    while (token != NULL && idx < 5) {
        values[idx++] = atof(token);
        token = strtok(NULL, ",");
    }
    for (int i = 0; i < 4; i++) {
        targetSpeeds[i] = values[i];
    }
    obstacle = (values[4] > 0);
}

void driveMotors() {
    if (obstacle) {
        stopAll();
        return;
    }
    // Map rad/s to PWM (0-255)
    int pwm1 = constrain(abs(targetSpeeds[0]) * 25.5, 0, 255);
    int pwm2 = constrain(abs(targetSpeeds[1]) * 25.5, 0, 255);
    int pwm3 = constrain(abs(targetSpeeds[2]) * 25.5, 0, 255);
    int pwm4 = constrain(abs(targetSpeeds[3]) * 25.5, 0, 255);

    // Motor 1 (Front-Left)
    analogWrite(ENA, pwm1);
    digitalWrite(IN1, targetSpeeds[0] >= 0 ? HIGH : LOW);
    digitalWrite(IN2, targetSpeeds[0] >= 0 ? LOW : HIGH);

    // Motor 2 (Front-Right)
    analogWrite(ENB, pwm2);
    digitalWrite(IN3, targetSpeeds[1] >= 0 ? HIGH : LOW);
    digitalWrite(IN4, targetSpeeds[1] >= 0 ? LOW : HIGH);

    // Motor 3 (Rear-Right)
    analogWrite(ENC, pwm3);
    digitalWrite(IN5, targetSpeeds[2] >= 0 ? HIGH : LOW);
    digitalWrite(IN6, targetSpeeds[2] >= 0 ? LOW : HIGH);

    // Motor 4 (Rear-Left)
    analogWrite(ENC2, pwm4);
    digitalWrite(IN7, targetSpeeds[3] >= 0 ? HIGH : LOW);
    digitalWrite(IN8, targetSpeeds[3] >= 0 ? LOW : HIGH);
}

void stopAll() {
    analogWrite(ENA, 0);
    analogWrite(ENB, 0);
    analogWrite(ENC, 0);
    analogWrite(ENC2, 0);
}

float readUltrasonic(int trigPin, int echoPin) {
    digitalWrite(trigPin, LOW);
    delayMicroseconds(2);
    digitalWrite(trigPin, HIGH);
    delayMicroseconds(10);
    digitalWrite(trigPin, LOW);
    long duration = pulseIn(echoPin, HIGH, 30000);
    return duration * 0.034 / 2.0;  // cm to m
}

void sendSensorData() {
    float d1 = readUltrasonic(TRIG1, ECHO1);
    float d2 = readUltrasonic(TRIG2, ECHO2);
    float d3 = readUltrasonic(TRIG3, ECHO3);
    float d4 = readUltrasonic(TRIG4, ECHO4);
    Serial.print(d1); Serial.print(",");
    Serial.print(d2); Serial.print(",");
    Serial.print(d3); Serial.print(",");
    Serial.println(d4);
}
'''
