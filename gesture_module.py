"""
gesture_module.py
EyeNav – Gesture-to-Action Mapping Module
------------------------------------------
Interprets raw facial measurements (EAR, MAR, nose position) into
high-level gesture strings that the rest of the application can act on.

Gestures returned:
  'left_click'        – deliberate left-eye blink
  'right_click'       – deliberate right-eye blink
  'mouth_scroll_up'   – mouth open while head tilted up
  'mouth_scroll_down' – mouth open while head level / tilted down
  None                – no gesture this frame
"""

import time
import pyautogui

from detection_module import (
    get_left_ear,
    get_right_ear,
    calculate_mar,
)


class GestureMapper:
    """
    Stateful gesture interpreter.

    Owns blink-timing state and mouth-scroll cooldown so that the
    tracker thread can simply call detect_*() each frame.
    """

    def __init__(self):
        # ── Blink thresholds ──────────────────────────────────────
        self.blink_threshold    = 0.21   # EAR below this → eye considered closed
        self.blink_duration_min = 0.15   # seconds – too short = noise
        self.blink_duration_max = 0.80   # seconds – too long = wink, not click
        self.click_cooldown     = 0.50   # minimum time between same-eye clicks

        # ── Per-eye state ─────────────────────────────────────────
        self.left_eye_closed_time  = 0.0
        self.right_eye_closed_time = 0.0
        self.last_left_click       = 0.0
        self.last_right_click      = 0.0

        # ── Mouth-scroll thresholds ───────────────────────────────
        self.mouth_open_threshold = 0.06   # MAR below this → mouth closed
        self.mouth_max_mar        = 0.35   # MAR for maximum scroll speed
        self.scroll_cooldown      = 0.05   # seconds between scroll events
        self.last_scroll_time     = 0.0

    # ------------------------------------------------------------------
    # Blink detection
    # ------------------------------------------------------------------

    def detect_blink(self, landmarks):
        """
        Check landmarks for a deliberate single-eye blink.

        Returns
        -------
        str or None
        """
        left_ear  = get_left_ear(landmarks)
        right_ear = get_right_ear(landmarks)
        now       = time.time()

        # ── Left eye ──────────────────────────────────────────────
        if left_ear < self.blink_threshold:
            if self.left_eye_closed_time == 0:
                self.left_eye_closed_time = now
        else:
            if self.left_eye_closed_time > 0:
                duration = now - self.left_eye_closed_time
                if (self.blink_duration_min < duration < self.blink_duration_max
                        and now - self.last_left_click > self.click_cooldown):
                    self.last_left_click      = now
                    self.left_eye_closed_time = 0
                    return 'left_click'
                self.left_eye_closed_time = 0

        # ── Right eye ─────────────────────────────────────────────
        if right_ear < self.blink_threshold:
            if self.right_eye_closed_time == 0:
                self.right_eye_closed_time = now
        else:
            if self.right_eye_closed_time > 0:
                duration = now - self.right_eye_closed_time
                if (self.blink_duration_min < duration < self.blink_duration_max
                        and now - self.last_right_click > self.click_cooldown):
                    self.last_right_click      = now
                    self.right_eye_closed_time = 0
                    return 'right_click'
                self.right_eye_closed_time = 0

        return None

    # ------------------------------------------------------------------
    # Mouth-scroll detection
    # ------------------------------------------------------------------

    def detect_mouth_scroll(self, landmarks, frame_shape,
                            calibration_data, scroll_speed):
        """
        Detect mouth openness and head pitch to produce a scroll gesture.

        Parameters
        ----------
        landmarks        : MediaPipe face landmark list
        frame_shape      : (h, w, ...) tuple
        calibration_data : dict with key 'nose_center' → (x, y) or None
        scroll_speed     : int – maximum scroll units per event

        Returns
        -------
        str or None
            'mouth_scroll_up' | 'mouth_scroll_down' | None
        """
        mar = calculate_mar(landmarks)

        if mar <= self.mouth_open_threshold:
            return None

        now = time.time()
        if now - self.last_scroll_time < self.scroll_cooldown:
            return None

        # Proportional scroll amount
        openness      = min((mar - self.mouth_open_threshold) /
                            (self.mouth_max_mar - self.mouth_open_threshold), 1.0)
        scroll_amount = max(1, int(openness * scroll_speed))

        # Determine direction from nose-Y vs. calibration center
        h      = frame_shape[0]
        nose_y = landmarks[1].y * h

        direction = 'down'
        if calibration_data.get('nose_center') is not None:
            calib_y      = calibration_data['nose_center'][1]
            pitch_offset = nose_y - calib_y
            direction    = 'up' if pitch_offset < -5 else 'down'

        self.last_scroll_time = now

        if direction == 'up':
            pyautogui.scroll(scroll_amount)
            return 'mouth_scroll_up'
        else:
            pyautogui.scroll(-scroll_amount)
            return 'mouth_scroll_down'
