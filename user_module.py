"""
user_module.py
EyeNav – User Module
----------------------
All PyQt5 UI code: MainWindow, settings panel, gesture log, and the
signal/slot wiring that connects the UI to the EyeTracker backend.
"""

import time
import cv2
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QGroupBox, QSlider, QCheckBox,
    QProgressBar, QMessageBox,
)
from PyQt5.QtCore  import Qt
from PyQt5.QtGui   import QImage, QPixmap, QFont


_APP_STYLESHEET = """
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
QPushButton:hover    { background-color: #14a085; }
QPushButton:pressed  { background-color: #0a5f62; }
QPushButton:disabled { background-color: #555555; color: #888888; }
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
QCheckBox        { color: #ffffff; }
QCheckBox::indicator { width: 18px; height: 18px; }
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
"""


class MainWindow(QMainWindow):
    """
    Main application window.

    Parameters
    ----------
    tracker : EyeTracker
        The QThread backend (defined in main.py).
    """

    def __init__(self, tracker):
        super().__init__()
        self.tracker = tracker
        self._init_ui()
        self._setup_connections()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _init_ui(self):
        self.setWindowTitle("EyeNav - Eye Tracking Control")
        self.setGeometry(100, 100, 1200, 800)
        self.setStyleSheet(_APP_STYLESHEET)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(20)
        root.setContentsMargins(20, 20, 20, 20)

        # ── Title ─────────────────────────────────────────────────
        title = QLabel("👁️ EyeNav - Hands-Free Computer Control")
        title.setFont(QFont("Arial", 24, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #14a085; margin-bottom: 10px;")
        root.addWidget(title)

        # ── Two-column content ─────────────────────────────────────
        content = QHBoxLayout()
        content.addLayout(self._build_left_panel())
        content.addLayout(self._build_right_panel())
        root.addLayout(content)

    def _build_left_panel(self):
        layout = QVBoxLayout()

        # Video feed
        self.video_label = QLabel("Camera feed will appear here")
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setMaximumSize(640, 480)
        self.video_label.setStyleSheet(
            "border: 2px solid #0d7377; background-color: #000000;"
        )
        self.video_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.video_label)

        # Status
        self.status_label = QLabel("Status: Ready")
        self.status_label.setStyleSheet(
            "font-size: 14px; color: #14a085; padding: 10px;"
        )
        self.status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status_label)

        return layout

    def _build_right_panel(self):
        layout = QVBoxLayout()
        layout.setSpacing(15)

        # ── Controls ──────────────────────────────────────────────
        ctrl_group  = QGroupBox("Controls")
        ctrl_layout = QVBoxLayout()

        self.start_btn = QPushButton("▶ Start Camera")
        self.start_btn.setMinimumHeight(50)
        ctrl_layout.addWidget(self.start_btn)

        self.calibrate_btn = QPushButton("🎯 Calibrate")
        self.calibrate_btn.setMinimumHeight(50)
        self.calibrate_btn.setEnabled(False)
        ctrl_layout.addWidget(self.calibrate_btn)

        self.control_btn = QPushButton("🖱️ Start Control Mode")
        self.control_btn.setMinimumHeight(50)
        self.control_btn.setEnabled(False)
        ctrl_layout.addWidget(self.control_btn)

        self.stop_btn = QPushButton("⏹ Stop")
        self.stop_btn.setMinimumHeight(50)
        self.stop_btn.setEnabled(False)
        ctrl_layout.addWidget(self.stop_btn)

        ctrl_group.setLayout(ctrl_layout)
        layout.addWidget(ctrl_group)

        # ── Calibration progress ───────────────────────────────────
        calib_group  = QGroupBox("Calibration Progress")
        calib_layout = QVBoxLayout()
        self.calib_progress = QProgressBar()
        self.calib_progress.setValue(0)
        calib_layout.addWidget(self.calib_progress)
        calib_group.setLayout(calib_layout)
        layout.addWidget(calib_group)

        # ── Settings ──────────────────────────────────────────────
        settings_group  = QGroupBox("Settings")
        settings_layout = QVBoxLayout()

        settings_layout.addWidget(QLabel("Cursor Sensitivity"))
        self.sensitivity_slider = QSlider(Qt.Horizontal)
        self.sensitivity_slider.setMinimum(5)
        self.sensitivity_slider.setMaximum(30)
        self.sensitivity_slider.setValue(15)
        self.sensitivity_slider.setTickPosition(QSlider.TicksBelow)
        self.sensitivity_slider.setTickInterval(5)
        settings_layout.addWidget(self.sensitivity_slider)

        settings_layout.addWidget(QLabel("Scroll Speed"))
        self.scroll_slider = QSlider(Qt.Horizontal)
        self.scroll_slider.setMinimum(5)
        self.scroll_slider.setMaximum(50)
        self.scroll_slider.setValue(20)
        self.scroll_slider.setTickPosition(QSlider.TicksBelow)
        self.scroll_slider.setTickInterval(10)
        settings_layout.addWidget(self.scroll_slider)

        self.smoothing_check = QCheckBox("Enable Cursor Smoothing")
        self.smoothing_check.setChecked(True)
        settings_layout.addWidget(self.smoothing_check)

        settings_group.setLayout(settings_layout)
        layout.addWidget(settings_group)

        # ── Gesture log ───────────────────────────────────────────
        log_group  = QGroupBox("Recent Gestures")
        log_layout = QVBoxLayout()
        self.gesture_log = QLabel("No gestures detected")
        self.gesture_log.setStyleSheet(
            "background-color: #2d2d2d; padding: 10px; border-radius: 5px;"
        )
        self.gesture_log.setWordWrap(True)
        self.gesture_log.setMinimumHeight(100)
        self.gesture_log.setAlignment(Qt.AlignTop)
        log_layout.addWidget(self.gesture_log)
        log_group.setLayout(log_layout)
        layout.addWidget(log_group)

        # ── Instructions ──────────────────────────────────────────
        instr_group  = QGroupBox("How to Use")
        instr_layout = QVBoxLayout()
        instr_text   = QLabel(
            "1. Click 'Start Camera' to begin\n"
            "2. Click 'Calibrate' and look at center\n"
            "3. Click 'Start Control Mode'\n"
            "4. Move head to move cursor\n"
            "5. Blink left eye to left click\n"
            "6. Blink right eye to right click\n"
            "7. Open mouth to scroll (wider = faster)\n"
            "8. Tilt head up/down for scroll direction"
        )
        instr_text.setStyleSheet("font-size: 12px; line-height: 1.5;")
        instr_text.setWordWrap(True)
        instr_layout.addWidget(instr_text)
        instr_group.setLayout(instr_layout)
        layout.addWidget(instr_group)

        layout.addStretch()
        return layout

    # ------------------------------------------------------------------
    # Signal / slot wiring
    # ------------------------------------------------------------------

    def _setup_connections(self):
        # Button → action
        self.start_btn.clicked.connect(self._start_camera)
        self.calibrate_btn.clicked.connect(self._calibrate)
        self.control_btn.clicked.connect(self._toggle_control_mode)
        self.stop_btn.clicked.connect(self._stop_camera)

        # Tracker signals → UI updates
        self.tracker.frame_ready.connect(self._update_frame)
        self.tracker.gesture_detected.connect(self._on_gesture_detected)
        self.tracker.calibration_progress.connect(self._update_calibration_progress)
        self.tracker.error_occurred.connect(self._on_error)

        # Settings → tracker
        self.sensitivity_slider.valueChanged.connect(self._update_sensitivity)
        self.scroll_slider.valueChanged.connect(self._update_scroll_speed)
        self.smoothing_check.stateChanged.connect(self._update_smoothing)

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------

    def _start_camera(self):
        self.tracker.start()
        self.start_btn.setEnabled(False)
        self.calibrate_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.status_label.setText("Status: Camera Active")

    def _calibrate(self):
        self.tracker.start_calibration()
        self.status_label.setText("Status: Calibrating – Look at centre")

    def _toggle_control_mode(self):
        if not self.tracker.control_mode:
            self.tracker.start_control_mode()
            self.control_btn.setText("⏸ Stop Control Mode")
            self.status_label.setText("Status: Control Mode Active")
        else:
            self.tracker.stop_control_mode()
            self.control_btn.setText("🖱️ Start Control Mode")
            self.status_label.setText("Status: Control Mode Stopped")

    def _stop_camera(self):
        self.tracker.stop()
        self.start_btn.setEnabled(True)
        self.calibrate_btn.setEnabled(False)
        self.control_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.video_label.clear()
        self.video_label.setText("Camera feed will appear here")
        self.status_label.setText("Status: Stopped")

    # ------------------------------------------------------------------
    # Tracker signal handlers
    # ------------------------------------------------------------------

    def _update_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)
        self.video_label.setPixmap(
            pixmap.scaled(self.video_label.size(),
                          Qt.KeepAspectRatio,
                          Qt.SmoothTransformation)
        )

    def _on_gesture_detected(self, gesture):
        names = {
            'left_click':        '🖱️ Left Click',
            'right_click':       '🖱️ Right Click',
            'mouth_scroll_up':   '⬆️ Mouth Scroll Up',
            'mouth_scroll_down': '⬇️ Mouth Scroll Down',
            'calibration_complete': '✅ Calibration Complete',
        }
        display   = names.get(gesture, gesture)
        timestamp = time.strftime("%H:%M:%S")
        self.gesture_log.setText(f"[{timestamp}] {display}")

        if gesture == 'calibration_complete':
            self.control_btn.setEnabled(True)
            self.status_label.setText("Status: Calibrated – Ready for control")
            QMessageBox.information(
                self, "Calibration Complete",
                "Calibration successful! You can now start control mode."
            )

    def _update_calibration_progress(self, value):
        self.calib_progress.setValue(value)

    def _on_error(self, msg):
        QMessageBox.critical(self, "Error", msg)
        self.status_label.setText(f"Status: Error – {msg}")

    # ------------------------------------------------------------------
    # Settings handlers
    # ------------------------------------------------------------------

    def _update_sensitivity(self, value):
        self.tracker.calibration.sensitivity = value / 10.0

    def _update_scroll_speed(self, value):
        self.tracker.gesture_mapper.scroll_speed   = value
        # keep tracker-level attribute in sync for convenience
        self.tracker.scroll_speed = value

    def _update_smoothing(self, state):
        enabled = (state == Qt.Checked)
        self.tracker.calibration.smoothing = enabled

    # ------------------------------------------------------------------
    # Window close
    # ------------------------------------------------------------------

    def closeEvent(self, event):
        self.tracker.stop()
        event.accept()
