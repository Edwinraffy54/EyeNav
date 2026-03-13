"""
EyeNav - Eye Tracking Desktop Control System
Hands-free computer control using eye movements and blinks
"""

import sys
import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
import pyautogui
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QFrame, QStackedWidget,
                             QProgressBar, QMessageBox, QSlider, QCheckBox, QGroupBox)
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont, QPalette, QColor
import time
from collections import deque
from scipy.spatial import distance as dist

# Path to the FaceLandmarker model file
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'face_landmarker.task')

# Disable PyAutoGUI fail-safe
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.01


class EyeTracker(QThread):
    """Eye tracking thread that processes webcam feed and detects gestures"""

    frame_ready = pyqtSignal(np.ndarray)
    gesture_detected = pyqtSignal(str)
    calibration_progress = pyqtSignal(int)
    error_occurred = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.running = False
        self.control_mode = False
        self.calibrated = False
        self.calibration_mode = False

        # MediaPipe FaceLandmarker
        self.landmarker = None

        # Camera
        self.cap = None
        self.screen_width, self.screen_height = pyautogui.size()

        # Calibration data
        self.calibration_data = {
            'nose_center': None,
            'eye_left_center': None,
            'eye_right_center': None,
            'screen_bounds': None
        }

        # Smoothing buffers
        self.nose_positions = deque(maxlen=5)
        self.gaze_positions = deque(maxlen=3)

        # Blink detection
        self.left_eye_closed_time = 0
        self.right_eye_closed_time = 0
        self.last_left_click = 0
        self.last_right_click = 0
        self.blink_threshold = 0.21
        self.blink_duration_min = 0.15
        self.blink_duration_max = 0.8

        # Mouth scroll state
        self.mouth_open_threshold = 0.06
        self.mouth_max_mar = 0.35
        self.last_scroll_time = 0.0
        self.scroll_cooldown = 0.05  # seconds between scroll events

        # Settings
        self.sensitivity = 1.5
        self.scroll_speed = 20
        self.smoothing = True

    def initialize_camera(self):
        """Initialize webcam and MediaPipe FaceLandmarker"""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.error_occurred.emit("Camera not found")
                return False

            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)

            # Create FaceLandmarker with VIDEO running mode
            options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.landmarker = vision.FaceLandmarker.create_from_options(options)
            return True
        except Exception as e:
            self.error_occurred.emit(f"Camera initialization failed: {str(e)}")
            return False

    def calculate_ear(self, eye_landmarks):
        """Calculate Eye Aspect Ratio for blink detection"""
        A = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
        B = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
        C = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
        ear = (A + B) / (2.0 * C)
        return ear

    def get_eye_landmarks(self, landmarks, indices):
        """Extract eye landmarks from face mesh"""
        return np.array([(landmarks[i].x, landmarks[i].y) for i in indices])

    def calculate_mar(self, landmarks):
        """Calculate Mouth Aspect Ratio for mouth open/close detection"""
        # Upper lip top (13), lower lip bottom (14)
        # Left corner (78), right corner (308)
        # Additional vertical points: upper inner (81, 311), lower inner (178, 402)
        upper_lip = np.array([landmarks[13].x, landmarks[13].y])
        lower_lip = np.array([landmarks[14].x, landmarks[14].y])
        left_corner = np.array([landmarks[78].x, landmarks[78].y])
        right_corner = np.array([landmarks[308].x, landmarks[308].y])

        # Additional vertical distances for better accuracy
        upper_inner_l = np.array([landmarks[81].x, landmarks[81].y])
        upper_inner_r = np.array([landmarks[311].x, landmarks[311].y])
        lower_inner_l = np.array([landmarks[178].x, landmarks[178].y])
        lower_inner_r = np.array([landmarks[402].x, landmarks[402].y])

        # Vertical distances
        v1 = dist.euclidean(upper_lip, lower_lip)
        v2 = dist.euclidean(upper_inner_l, lower_inner_l)
        v3 = dist.euclidean(upper_inner_r, lower_inner_r)

        # Horizontal distance
        h = dist.euclidean(left_corner, right_corner)

        if h == 0:
            return 0.0

        mar = (v1 + v2 + v3) / (3.0 * h)
        return mar

    def detect_blink(self, landmarks):
        """Detect left and right eye blinks separately"""
        # Left eye indices
        LEFT_EYE = [33, 160, 158, 133, 153, 144]
        # Right eye indices
        RIGHT_EYE = [362, 385, 387, 263, 373, 380]

        left_eye = self.get_eye_landmarks(landmarks, LEFT_EYE)
        right_eye = self.get_eye_landmarks(landmarks, RIGHT_EYE)

        left_ear = self.calculate_ear(left_eye)
        right_ear = self.calculate_ear(right_eye)

        current_time = time.time()

        # Left eye blink detection
        if left_ear < self.blink_threshold:
            if self.left_eye_closed_time == 0:
                self.left_eye_closed_time = current_time
        else:
            if self.left_eye_closed_time > 0:
                blink_duration = current_time - self.left_eye_closed_time
                if (self.blink_duration_min < blink_duration < self.blink_duration_max and
                        current_time - self.last_left_click > 0.5):
                    self.last_left_click = current_time
                    return 'left_click'
                self.left_eye_closed_time = 0

        # Right eye blink detection
        if right_ear < self.blink_threshold:
            if self.right_eye_closed_time == 0:
                self.right_eye_closed_time = current_time
        else:
            if self.right_eye_closed_time > 0:
                blink_duration = current_time - self.right_eye_closed_time
                if (self.blink_duration_min < blink_duration < self.blink_duration_max and
                        current_time - self.last_right_click > 0.5):
                    self.last_right_click = current_time
                    return 'right_click'
                self.right_eye_closed_time = 0

        return None

    def detect_mouth_scroll(self, landmarks, frame_shape):
        """Detect mouth open/close for scroll control.
        
        Mouth open = scroll active, speed proportional to mouth openness.
        Head pitch (nose relative to calibration) determines scroll direction.
        Fully closed mouth = no scroll.
        """
        mar = self.calculate_mar(landmarks)

        # Mouth must be open beyond threshold to scroll
        if mar <= self.mouth_open_threshold:
            return None

        current_time = time.time()
        # Cooldown to prevent too many scroll events per second
        if current_time - self.last_scroll_time < self.scroll_cooldown:
            return None

        # Calculate proportional scroll speed
        # Normalize MAR from [threshold, max_mar] to [0, 1]
        openness = min((mar - self.mouth_open_threshold) / 
                       (self.mouth_max_mar - self.mouth_open_threshold), 1.0)
        scroll_amount = max(1, int(openness * self.scroll_speed))

        # Determine scroll direction from head pitch
        # Compare nose tip Y to calibration center Y
        h, w = frame_shape[:2]
        nose_y = landmarks[1].y * h

        direction = 'down'  # default scroll direction
        if self.calibrated and self.calibration_data['nose_center'] is not None:
            calib_y = self.calibration_data['nose_center'][1]
            pitch_offset = nose_y - calib_y
            if pitch_offset < -5:  # head tilted up
                direction = 'up'
            else:
                direction = 'down'

        self.last_scroll_time = current_time

        if direction == 'up':
            pyautogui.scroll(scroll_amount)
            return 'mouth_scroll_up'
        else:
            pyautogui.scroll(-scroll_amount)
            return 'mouth_scroll_down'

    def move_cursor(self, landmarks, frame_shape):
        """Move cursor based on nose position"""
        if not self.calibrated or self.calibration_data['nose_center'] is None:
            return

        h, w = frame_shape[:2]
        nose_tip = landmarks[1]

        # Get current nose position
        nose_x = nose_tip.x * w
        nose_y = nose_tip.y * h

        # Add to smoothing buffer
        self.nose_positions.append((nose_x, nose_y))

        if self.smoothing and len(self.nose_positions) > 1:
            avg_x = sum(p[0] for p in self.nose_positions) / len(self.nose_positions)
            avg_y = sum(p[1] for p in self.nose_positions) / len(self.nose_positions)
        else:
            avg_x, avg_y = nose_x, nose_y

        # Calculate offset from calibration center
        calib_x, calib_y = self.calibration_data['nose_center']
        offset_x = (avg_x - calib_x) * self.sensitivity
        offset_y = (avg_y - calib_y) * self.sensitivity

        # Map to screen coordinates
        screen_x = self.screen_width / 2 + offset_x * 10
        screen_y = self.screen_height / 2 + offset_y * 10

        # Clamp to screen bounds
        screen_x = max(0, min(self.screen_width - 1, screen_x))
        screen_y = max(0, min(self.screen_height - 1, screen_y))

        # Move cursor
        pyautogui.moveTo(screen_x, screen_y, _pause=False)

    def perform_calibration(self, landmarks, frame_shape):
        """Calibrate the system with current face position"""
        h, w = frame_shape[:2]

        nose_tip = landmarks[1]
        left_eye = landmarks[159]
        right_eye = landmarks[386]

        self.calibration_data['nose_center'] = (nose_tip.x * w, nose_tip.y * h)
        self.calibration_data['eye_left_center'] = (left_eye.x * w, left_eye.y * h)
        self.calibration_data['eye_right_center'] = (right_eye.x * w, right_eye.y * h)
        self.calibration_data['screen_bounds'] = (self.screen_width, self.screen_height)

        self.calibrated = True
        self.calibration_mode = False
        self.calibration_progress.emit(100)
        self.gesture_detected.emit("calibration_complete")

    def run(self):
        """Main tracking loop"""
        if not self.initialize_camera():
            return

        self.running = True
        frame_timestamp_ms = 0

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Create MediaPipe Image and detect landmarks
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            frame_timestamp_ms += 33  # ~30fps
            result = self.landmarker.detect_for_video(mp_image, frame_timestamp_ms)

            if result.face_landmarks:
                landmarks = result.face_landmarks[0]

                # Draw face landmarks on frame
                h, w = frame.shape[:2]
                for lm in landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 1, (0, 255, 0), -1)

                # Calibration mode
                if self.calibration_mode:
                    cv2.putText(frame, "Look at the center and press SPACE",
                                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    self.perform_calibration(landmarks, frame.shape)

                # Control mode
                elif self.control_mode and self.calibrated:
                    # Move cursor
                    self.move_cursor(landmarks, frame.shape)

                    # Detect blinks
                    blink_result = self.detect_blink(landmarks)
                    if blink_result:
                        if blink_result == 'left_click':
                            pyautogui.click()
                            self.gesture_detected.emit("left_click")
                        elif blink_result == 'right_click':
                            pyautogui.rightClick()
                            self.gesture_detected.emit("right_click")

                    # Detect mouth open/close for scrolling
                    mouth_result = self.detect_mouth_scroll(landmarks, frame.shape)
                    if mouth_result:
                        self.gesture_detected.emit(mouth_result)

                    # Display status
                    cv2.putText(frame, "CONTROL MODE ACTIVE", (20, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "No face detected", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            self.frame_ready.emit(frame)

        self.cleanup()

    def start_calibration(self):
        """Start calibration process"""
        self.calibration_mode = True
        self.control_mode = False
        self.calibration_progress.emit(0)

    def start_control_mode(self):
        """Start control mode"""
        if self.calibrated:
            self.control_mode = True
            self.calibration_mode = False
        else:
            self.error_occurred.emit("Please calibrate first")

    def stop_control_mode(self):
        """Stop control mode"""
        self.control_mode = False
        self.nose_positions.clear()

    def cleanup(self):
        """Cleanup resources"""
        if self.cap:
            self.cap.release()
        if self.landmarker:
            self.landmarker.close()

    def stop(self):
        """Stop the tracking thread"""
        self.running = False
        self.control_mode = False
        self.wait()


class MainWindow(QMainWindow):
    """Main application window"""

    def __init__(self):
        super().__init__()
        self.tracker = EyeTracker()
        self.init_ui()
        self.setup_connections()

    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("EyeNav - Eye Tracking Control")
        self.setGeometry(100, 100, 1200, 800)
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
            }
            QLabel {
                color: #ffffff;
            }
            QPushButton {
                background-color: #0d7377;
                color: white;
                border: none;
                padding: 10px 20px;
                font-size: 14px;
                font-weight: bold;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #14a085;
            }
            QPushButton:pressed {
                background-color: #0a5f62;
            }
            QPushButton:disabled {
                background-color: #555555;
                color: #888888;
            }
            QGroupBox {
                color: #ffffff;
                border: 2px solid #0d7377;
                border-radius: 5px;
                margin-top: 10px;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
            QSlider::groove:horizontal {
                border: 1px solid #999999;
                height: 8px;
                background: #333333;
                margin: 2px 0;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #0d7377;
                border: 1px solid #0d7377;
                width: 18px;
                margin: -5px 0;
                border-radius: 9px;
            }
            QCheckBox {
                color: #ffffff;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
            }
            QProgressBar {
                border: 2px solid #0d7377;
                border-radius: 5px;
                text-align: center;
                color: white;
                background-color: #2d2d2d;
            }
            QProgressBar::chunk {
                background-color: #0d7377;
                border-radius: 3px;
            }
        """)

        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(20, 20, 20, 20)

        # Title
        title_label = QLabel("👁️ EyeNav - Hands-Free Computer Control")
        title_font = QFont("Arial", 24, QFont.Bold)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("color: #14a085; margin-bottom: 10px;")
        main_layout.addWidget(title_label)

        # Content layout
        content_layout = QHBoxLayout()

        # Left panel - Video feed
        left_panel = QVBoxLayout()

        self.video_label = QLabel()
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setMaximumSize(640, 480)
        self.video_label.setStyleSheet("border: 2px solid #0d7377; background-color: #000000;")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setText("Camera feed will appear here")
        left_panel.addWidget(self.video_label)

        # Status label
        self.status_label = QLabel("Status: Ready")
        self.status_label.setStyleSheet("font-size: 14px; color: #14a085; padding: 10px;")
        self.status_label.setAlignment(Qt.AlignCenter)
        left_panel.addWidget(self.status_label)

        content_layout.addLayout(left_panel)

        # Right panel - Controls
        right_panel = QVBoxLayout()
        right_panel.setSpacing(15)

        # Control buttons
        controls_group = QGroupBox("Controls")
        controls_layout = QVBoxLayout()

        self.start_btn = QPushButton("▶ Start Camera")
        self.start_btn.setMinimumHeight(50)
        controls_layout.addWidget(self.start_btn)

        self.calibrate_btn = QPushButton("🎯 Calibrate")
        self.calibrate_btn.setMinimumHeight(50)
        self.calibrate_btn.setEnabled(False)
        controls_layout.addWidget(self.calibrate_btn)

        self.control_btn = QPushButton("🖱️ Start Control Mode")
        self.control_btn.setMinimumHeight(50)
        self.control_btn.setEnabled(False)
        controls_layout.addWidget(self.control_btn)

        self.stop_btn = QPushButton("⏹ Stop")
        self.stop_btn.setMinimumHeight(50)
        self.stop_btn.setEnabled(False)
        controls_layout.addWidget(self.stop_btn)

        controls_group.setLayout(controls_layout)
        right_panel.addWidget(controls_group)

        # Calibration progress
        calib_group = QGroupBox("Calibration Progress")
        calib_layout = QVBoxLayout()

        self.calib_progress = QProgressBar()
        self.calib_progress.setValue(0)
        calib_layout.addWidget(self.calib_progress)

        calib_group.setLayout(calib_layout)
        right_panel.addWidget(calib_group)

        # Settings
        settings_group = QGroupBox("Settings")
        settings_layout = QVBoxLayout()

        # Sensitivity
        sens_label = QLabel("Cursor Sensitivity")
        settings_layout.addWidget(sens_label)

        self.sensitivity_slider = QSlider(Qt.Horizontal)
        self.sensitivity_slider.setMinimum(5)
        self.sensitivity_slider.setMaximum(30)
        self.sensitivity_slider.setValue(15)
        self.sensitivity_slider.setTickPosition(QSlider.TicksBelow)
        self.sensitivity_slider.setTickInterval(5)
        settings_layout.addWidget(self.sensitivity_slider)

        # Scroll speed
        scroll_label = QLabel("Scroll Speed")
        settings_layout.addWidget(scroll_label)

        self.scroll_slider = QSlider(Qt.Horizontal)
        self.scroll_slider.setMinimum(5)
        self.scroll_slider.setMaximum(50)
        self.scroll_slider.setValue(20)
        self.scroll_slider.setTickPosition(QSlider.TicksBelow)
        self.scroll_slider.setTickInterval(10)
        settings_layout.addWidget(self.scroll_slider)

        # Smoothing
        self.smoothing_check = QCheckBox("Enable Cursor Smoothing")
        self.smoothing_check.setChecked(True)
        settings_layout.addWidget(self.smoothing_check)

        settings_group.setLayout(settings_layout)
        right_panel.addWidget(settings_group)

        # Gesture log
        log_group = QGroupBox("Recent Gestures")
        log_layout = QVBoxLayout()

        self.gesture_log = QLabel("No gestures detected")
        self.gesture_log.setStyleSheet("background-color: #2d2d2d; padding: 10px; border-radius: 5px;")
        self.gesture_log.setWordWrap(True)
        self.gesture_log.setMinimumHeight(100)
        self.gesture_log.setAlignment(Qt.AlignTop)
        log_layout.addWidget(self.gesture_log)

        log_group.setLayout(log_layout)
        right_panel.addWidget(log_group)

        # Instructions
        instructions_group = QGroupBox("How to Use")
        instructions_layout = QVBoxLayout()

        instructions_text = QLabel(
            "1. Click 'Start Camera' to begin\n"
            "2. Click 'Calibrate' and look at center\n"
            "3. Click 'Start Control Mode'\n"
            "4. Move head to move cursor\n"
            "5. Blink left eye to left click\n"
            "6. Blink right eye to right click\n"
            "7. Open mouth to scroll (wider = faster)\n"
            "8. Tilt head up/down for scroll direction"
        )
        instructions_text.setStyleSheet("font-size: 12px; line-height: 1.5;")
        instructions_text.setWordWrap(True)
        instructions_layout.addWidget(instructions_text)

        instructions_group.setLayout(instructions_layout)
        right_panel.addWidget(instructions_group)

        right_panel.addStretch()

        content_layout.addLayout(right_panel)
        main_layout.addLayout(content_layout)

    def setup_connections(self):
        """Setup signal-slot connections"""
        self.start_btn.clicked.connect(self.start_camera)
        self.calibrate_btn.clicked.connect(self.calibrate)
        self.control_btn.clicked.connect(self.toggle_control_mode)
        self.stop_btn.clicked.connect(self.stop_camera)

        self.tracker.frame_ready.connect(self.update_frame)
        self.tracker.gesture_detected.connect(self.on_gesture_detected)
        self.tracker.calibration_progress.connect(self.update_calibration_progress)
        self.tracker.error_occurred.connect(self.on_error)

        self.sensitivity_slider.valueChanged.connect(self.update_sensitivity)
        self.scroll_slider.valueChanged.connect(self.update_scroll_speed)
        self.smoothing_check.stateChanged.connect(self.update_smoothing)

    def start_camera(self):
        """Start the camera and tracking"""
        self.tracker.start()
        self.start_btn.setEnabled(False)
        self.calibrate_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.status_label.setText("Status: Camera Active")

    def calibrate(self):
        """Start calibration"""
        self.tracker.start_calibration()
        self.status_label.setText("Status: Calibrating - Look at center")

    def toggle_control_mode(self):
        """Toggle control mode on/off"""
        if not self.tracker.control_mode:
            self.tracker.start_control_mode()
            self.control_btn.setText("⏸ Stop Control Mode")
            self.status_label.setText("Status: Control Mode Active")
        else:
            self.tracker.stop_control_mode()
            self.control_btn.setText("🖱️ Start Control Mode")
            self.status_label.setText("Status: Control Mode Stopped")

    def stop_camera(self):
        """Stop the camera and tracking"""
        self.tracker.stop()
        self.start_btn.setEnabled(True)
        self.calibrate_btn.setEnabled(False)
        self.control_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.video_label.clear()
        self.video_label.setText("Camera feed will appear here")
        self.status_label.setText("Status: Stopped")

    def update_frame(self, frame):
        """Update video frame display"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.video_label.setPixmap(pixmap.scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))

    def on_gesture_detected(self, gesture):
        """Handle detected gestures"""
        gesture_names = {
            'left_click': '🖱️ Left Click',
            'right_click': '🖱️ Right Click',
            'mouth_scroll_up': '⬆️ Mouth Scroll Up',
            'mouth_scroll_down': '⬇️ Mouth Scroll Down',
            'calibration_complete': '✅ Calibration Complete'
        }

        display_name = gesture_names.get(gesture, gesture)
        timestamp = time.strftime("%H:%M:%S")
        self.gesture_log.setText(f"[{timestamp}] {display_name}")

        if gesture == 'calibration_complete':
            self.control_btn.setEnabled(True)
            self.status_label.setText("Status: Calibrated - Ready for control")
            QMessageBox.information(self, "Calibration Complete",
                                    "Calibration successful! You can now start control mode.")

    def update_calibration_progress(self, value):
        """Update calibration progress bar"""
        self.calib_progress.setValue(value)

    def on_error(self, error_msg):
        """Handle errors"""
        QMessageBox.critical(self, "Error", error_msg)
        self.status_label.setText(f"Status: Error - {error_msg}")

    def update_sensitivity(self, value):
        """Update cursor sensitivity"""
        self.tracker.sensitivity = value / 10.0

    def update_scroll_speed(self, value):
        """Update scroll speed"""
        self.tracker.scroll_speed = value

    def update_smoothing(self, state):
        """Update smoothing setting"""
        self.tracker.smoothing = (state == Qt.Checked)

    def closeEvent(self, event):
        """Handle window close event"""
        self.tracker.stop()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    # Set dark palette
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(30, 30, 30))
    palette.setColor(QPalette.WindowText, Qt.white)
    palette.setColor(QPalette.Base, QColor(45, 45, 45))
    palette.setColor(QPalette.AlternateBase, QColor(30, 30, 30))
    palette.setColor(QPalette.ToolTipBase, Qt.white)
    palette.setColor(QPalette.ToolTipText, Qt.white)
    palette.setColor(QPalette.Text, Qt.white)
    palette.setColor(QPalette.Button, QColor(45, 45, 45))
    palette.setColor(QPalette.ButtonText, Qt.white)
    palette.setColor(QPalette.BrightText, Qt.red)
    palette.setColor(QPalette.Link, QColor(13, 115, 119))

    palette.setColor(QPalette.Highlight, QColor(13, 115, 119))
    palette.setColor(QPalette.HighlightedText, Qt.black)
    app.setPalette(palette)

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()