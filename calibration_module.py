"""
calibration_module.py
EyeNav – Calibration Module
-----------------------------
Records the user's natural head / eye / mouth position and converts
subsequent nose-position readings into smoothed screen coordinates.
"""

from collections import deque


class CalibrationModule:
    """
    Learns the user's neutral pose and maps head movement to cursor offsets.

    Attributes
    ----------
    calibrated      : bool   – True once perform_calibration() has been called
    sensitivity     : float  – Cursor sensitivity multiplier (default 1.5)
    smoothing       : bool   – Whether to average recent nose positions
    calibration_data: dict   – Stores nose_center, eye centres, screen_bounds
    """

    def __init__(self, screen_width, screen_height):
        self.screen_width  = screen_width
        self.screen_height = screen_height

        self.calibrated  = False
        self.sensitivity = 1.5
        self.smoothing   = True

        self.calibration_data = {
            'nose_center':       None,
            'eye_left_center':   None,
            'eye_right_center':  None,
            'screen_bounds':     None,
        }

        # Smoothing buffer (last 5 nose positions)
        self._nose_positions = deque(maxlen=5)

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def perform_calibration(self, landmarks, frame_shape):
        """
        Record the user's current neutral face position as the calibration origin.

        Parameters
        ----------
        landmarks   : MediaPipe face landmark list
        frame_shape : (h, w, ...) tuple

        Returns
        -------
        dict  A copy of the updated calibration_data
        """
        h, w = frame_shape[:2]

        nose_tip  = landmarks[1]
        left_eye  = landmarks[159]
        right_eye = landmarks[386]

        self.calibration_data['nose_center']      = (nose_tip.x  * w, nose_tip.y  * h)
        self.calibration_data['eye_left_center']  = (left_eye.x  * w, left_eye.y  * h)
        self.calibration_data['eye_right_center'] = (right_eye.x * w, right_eye.y * h)
        self.calibration_data['screen_bounds']    = (self.screen_width, self.screen_height)

        self.calibrated = True
        self._nose_positions.clear()

        return dict(self.calibration_data)

    # ------------------------------------------------------------------
    # Cursor mapping
    # ------------------------------------------------------------------

    def compute_cursor_position(self, landmarks, frame_shape):
        """
        Convert the current nose position to screen (x, y) coordinates.

        Parameters
        ----------
        landmarks   : MediaPipe face landmark list
        frame_shape : (h, w, ...) tuple

        Returns
        -------
        (float, float) or None
            Screen coordinates, or None if not yet calibrated.
        """
        if not self.calibrated or self.calibration_data['nose_center'] is None:
            return None

        h, w    = frame_shape[:2]
        nose_x  = landmarks[1].x * w
        nose_y  = landmarks[1].y * h

        self._nose_positions.append((nose_x, nose_y))

        if self.smoothing and len(self._nose_positions) > 1:
            avg_x = sum(p[0] for p in self._nose_positions) / len(self._nose_positions)
            avg_y = sum(p[1] for p in self._nose_positions) / len(self._nose_positions)
        else:
            avg_x, avg_y = nose_x, nose_y

        calib_x, calib_y = self.calibration_data['nose_center']
        offset_x = (avg_x - calib_x) * self.sensitivity
        offset_y = (avg_y - calib_y) * self.sensitivity

        screen_x = self.screen_width  / 2 + offset_x * 10
        screen_y = self.screen_height / 2 + offset_y * 10

        return screen_x, screen_y

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def clear_smoothing(self):
        """Discard buffered nose positions (call when stopping control mode)."""
        self._nose_positions.clear()

    def reset(self):
        """Full reset – clears calibration and smoothing buffer."""
        self.calibrated = False
        self.calibration_data = {
            'nose_center':      None,
            'eye_left_center':  None,
            'eye_right_center': None,
            'screen_bounds':    None,
        }
        self._nose_positions.clear()
