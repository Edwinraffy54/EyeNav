"""
detection_module.py
EyeNav – Detection Module
--------------------------
Pure-math facial-feature helpers that extract raw measurements
from MediaPipe face landmarks.  No side-effects, no I/O.
"""

import numpy as np
from scipy.spatial import distance as dist


# ---------------------------------------------------------------------------
# Landmark indices
# ---------------------------------------------------------------------------
LEFT_EYE_INDICES  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def get_eye_landmarks(landmarks, indices):
    """Return an (N, 2) numpy array of (x, y) for the given landmark indices."""
    return np.array([(landmarks[i].x, landmarks[i].y) for i in indices])


def calculate_ear(eye_landmarks):
    """
    Eye Aspect Ratio (EAR) – used for blink detection.

    Parameters
    ----------
    eye_landmarks : array-like, shape (6, 2)
        Six (x, y) landmark points ordered as:
        [p0_left, p1_top-inner, p2_top-outer,
         p3_right, p4_bot-inner, p5_bot-outer]

    Returns
    -------
    float  EAR value (lower ≈ more closed)
    """
    A = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
    B = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
    C = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
    return (A + B) / (2.0 * C)


def calculate_mar(landmarks):
    """
    Mouth Aspect Ratio (MAR) – used for mouth-open-close detection.

    Uses six MediaPipe face-mesh points for a robust vertical/horizontal ratio.

    Returns
    -------
    float  MAR value (higher ≈ more open)
    """
    upper_lip    = np.array([landmarks[13].x,  landmarks[13].y])
    lower_lip    = np.array([landmarks[14].x,  landmarks[14].y])
    left_corner  = np.array([landmarks[78].x,  landmarks[78].y])
    right_corner = np.array([landmarks[308].x, landmarks[308].y])

    upper_inner_l = np.array([landmarks[81].x,  landmarks[81].y])
    upper_inner_r = np.array([landmarks[311].x, landmarks[311].y])
    lower_inner_l = np.array([landmarks[178].x, landmarks[178].y])
    lower_inner_r = np.array([landmarks[402].x, landmarks[402].y])

    v1 = dist.euclidean(upper_lip,     lower_lip)
    v2 = dist.euclidean(upper_inner_l, lower_inner_l)
    v3 = dist.euclidean(upper_inner_r, lower_inner_r)
    h  = dist.euclidean(left_corner,   right_corner)

    if h == 0:
        return 0.0

    return (v1 + v2 + v3) / (3.0 * h)


def get_left_ear(landmarks):
    """Convenience: EAR for the left eye."""
    return calculate_ear(get_eye_landmarks(landmarks, LEFT_EYE_INDICES))


def get_right_ear(landmarks):
    """Convenience: EAR for the right eye."""
    return calculate_ear(get_eye_landmarks(landmarks, RIGHT_EYE_INDICES))
