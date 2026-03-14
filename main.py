"""
main.py
EyeNav – Entry Point & Orchestrator
--------------------------------------
Wires together all five modules:
  • detection_module   – EAR / MAR computations
  • gesture_module     – Blink + mouth-scroll interpretation
  • platform_module    – OS cursor / click / scroll calls
  • calibration_module – Neutral pose recording & cursor mapping
  • user_module        – PyQt5 MainWindow / UI

The EyeTracker QThread lives here because it owns the camera loop
and coordinates all four backend modules.
"""

import sys
import os
import threading
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore    import QThread, pyqtSignal
from PyQt5.QtGui     import QPalette, QColor
from PyQt5.QtCore    import Qt

# ── Local modules ─────────────────────────────────────────────────────
from platform_module    import PlatformInterface
from calibration_module import CalibrationModule
from gesture_module     import GestureMapper
from user_module        import MainWindow

# ── Model path ────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          'face_landmarker.task')


# ======================================================================
# EyeTracker – camera thread
# ======================================================================

class EyeTracker(QThread):
    """
    Background thread that drives the webcam loop.

    Signals
    -------
    frame_ready          : np.ndarray  – annotated BGR frame for the UI
    gesture_detected     : str         – gesture name from GestureMapper
    calibration_progress : int         – 0..100
    error_occurred       : str         – error message
    """

    frame_ready          = pyqtSignal(np.ndarray)
    gesture_detected     = pyqtSignal(str)
    calibration_progress = pyqtSignal(int)
    error_occurred       = pyqtSignal(str)

    def __init__(self):
        super().__init__()

        # ── Sub-modules ───────────────────────────────────────────
        self.platform       = PlatformInterface()
        screen_w, screen_h  = self.platform.screen_size()
        self.calibration    = CalibrationModule(screen_w, screen_h)
        self.gesture_mapper = GestureMapper()

        # ── State flags ───────────────────────────────────────────
        self.running          = False
        self.control_mode     = False
        self.calibration_mode = False

        # ── Convenience attribute (kept for user_module settings) ─
        self.scroll_speed = 20

        # ── MediaPipe ─────────────────────────────────────────────
        self.landmarker = None
        self.cap        = None

        # ── Pre-warm error (set by prewarm thread on failure) ─────
        self._prewarm_error: str | None = None

        # Start pre-warming camera + model immediately in the background
        # so by the time the user clicks "Start Camera" both are ready.
        self._prewarm_thread = threading.Thread(
            target=self._prewarm, daemon=True
        )
        self._prewarm_thread.start()

    # ------------------------------------------------------------------
    # Camera / landmarker initialisation
    # ------------------------------------------------------------------

    def _prewarm(self):
        """
        Background pre-warm: open camera + load MediaPipe model.
        Runs in a daemon thread immediately at construction time so that
        by the time the user clicks "Start Camera" both are already ready.
        """
        try:
            # CAP_DSHOW (DirectShow) opens the camera in ~200 ms on Windows
            # vs ~2-3 s with the default MSMF backend.
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self._prewarm_error = "Camera not found"
                return

            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS,           30)
            # Keep only the latest frame in the buffer to avoid stale-frame lag
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE,    1)

            options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.landmarker = vision.FaceLandmarker.create_from_options(options)

        except Exception as exc:
            self._prewarm_error = str(exc)

    def initialize_camera(self):
        """
        Called at the start of the QThread run() loop.
        Waits for the pre-warm thread (started at __init__) to finish,
        then checks whether it succeeded.
        """
        # Wait for pre-warm to complete (usually already done by now)
        self._prewarm_thread.join(timeout=10)

        if self._prewarm_error:
            self.error_occurred.emit(
                f"Camera initialisation failed: {self._prewarm_error}"
            )
            return False

        if self.cap is None or not self.cap.isOpened() or self.landmarker is None:
            self.error_occurred.emit("Camera initialisation failed (unknown error)")
            return False

        return True

    # ------------------------------------------------------------------
    # Main loop (QThread.run)
    # ------------------------------------------------------------------

    def run(self):
        if not self.initialize_camera():
            return

        self.running        = True
        frame_timestamp_ms  = 0

        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            frame     = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # ── MediaPipe detection ───────────────────────────────
            mp_image           = mp.Image(image_format=mp.ImageFormat.SRGB,
                                          data=rgb_frame)
            frame_timestamp_ms += 33          # ~30 fps
            result             = self.landmarker.detect_for_video(
                                     mp_image, frame_timestamp_ms)

            if result.face_landmarks:
                landmarks = result.face_landmarks[0]

                # Draw landmarks
                h, w = frame.shape[:2]
                for lm in landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 1, (0, 255, 0), -1)

                # ── Calibration mode ──────────────────────────────
                if self.calibration_mode:
                    cv2.putText(frame, "Look at the centre and press SPACE",
                                (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 255, 255), 2)
                    self.calibration.perform_calibration(landmarks, frame.shape)
                    self.calibration_mode = False
                    self.calibration_progress.emit(100)
                    self.gesture_detected.emit("calibration_complete")

                # ── Control mode ──────────────────────────────────
                elif self.control_mode and self.calibration.calibrated:

                    # Cursor movement (calibration_module → platform_module)
                    pos = self.calibration.compute_cursor_position(
                              landmarks, frame.shape)
                    if pos is not None:
                        self.platform.move_cursor(*pos)

                    # Blink gestures (gesture_module → platform_module)
                    blink = self.gesture_mapper.detect_blink(landmarks)
                    if blink == 'left_click':
                        self.platform.left_click()
                        self.gesture_detected.emit('left_click')
                    elif blink == 'right_click':
                        self.platform.right_click()
                        self.gesture_detected.emit('right_click')

                    # Mouth-scroll (gesture_module – calls pyautogui internally)
                    scroll = self.gesture_mapper.detect_mouth_scroll(
                        landmarks, frame.shape,
                        self.calibration.calibration_data,
                        self.scroll_speed,
                    )
                    if scroll:
                        self.gesture_detected.emit(scroll)

                    cv2.putText(frame, "CONTROL MODE ACTIVE",
                                (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 255, 0), 2)

            else:
                cv2.putText(frame, "No face detected",
                            (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2)

            self.frame_ready.emit(frame)

        self._cleanup()

    # ------------------------------------------------------------------
    # Control helpers (called from MainWindow / user_module)
    # ------------------------------------------------------------------

    def start_calibration(self):
        """Trigger a calibration capture on the next frame."""
        self.calibration_mode = True
        self.control_mode     = False
        self.calibration_progress.emit(0)

    def start_control_mode(self):
        if self.calibration.calibrated:
            self.control_mode     = True
            self.calibration_mode = False
        else:
            self.error_occurred.emit("Please calibrate first")

    def stop_control_mode(self):
        self.control_mode = False
        self.calibration.clear_smoothing()

    def stop(self):
        self.running      = False
        self.control_mode = False
        self.wait()

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _cleanup(self):
        if self.cap:
            self.cap.release()
        if self.landmarker:
            self.landmarker.close()


# ======================================================================
# Application entry point
# ======================================================================

def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    # Dark palette
    palette = QPalette()
    palette.setColor(QPalette.Window,          QColor(30, 30, 30))
    palette.setColor(QPalette.WindowText,      Qt.white)
    palette.setColor(QPalette.Base,            QColor(45, 45, 45))
    palette.setColor(QPalette.AlternateBase,   QColor(30, 30, 30))
    palette.setColor(QPalette.ToolTipBase,     Qt.white)
    palette.setColor(QPalette.ToolTipText,     Qt.white)
    palette.setColor(QPalette.Text,            Qt.white)
    palette.setColor(QPalette.Button,          QColor(45, 45, 45))
    palette.setColor(QPalette.ButtonText,      Qt.white)
    palette.setColor(QPalette.BrightText,      Qt.red)
    palette.setColor(QPalette.Link,            QColor(13, 115, 119))
    palette.setColor(QPalette.Highlight,       QColor(13, 115, 119))
    palette.setColor(QPalette.HighlightedText, Qt.black)
    app.setPalette(palette)

    tracker = EyeTracker()
    window  = MainWindow(tracker)
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()