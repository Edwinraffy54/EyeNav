"""
platform_module.py
EyeNav – Platform Interface Module
------------------------------------
Centralises all OS-level cursor and input events so the rest of the
application never calls pyautogui directly.
"""

import pyautogui

# Configure pyautogui once at import time
pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0.01


class PlatformInterface:
    """
    Thin wrapper around pyautogui.

    Using a class (rather than bare module-level functions) makes it
    straightforward to substitute a mock in tests or on headless CI.
    """

    def __init__(self):
        self._screen_width, self._screen_height = pyautogui.size()

    # ------------------------------------------------------------------
    # Screen information
    # ------------------------------------------------------------------

    def screen_size(self):
        """Return (width, height) of the primary screen."""
        return self._screen_width, self._screen_height

    # ------------------------------------------------------------------
    # Cursor movement
    # ------------------------------------------------------------------

    def move_cursor(self, x, y):
        """Move the OS cursor to (x, y), clamped to screen bounds."""
        x = max(0, min(self._screen_width  - 1, x))
        y = max(0, min(self._screen_height - 1, y))
        pyautogui.moveTo(x, y, _pause=False)

    # ------------------------------------------------------------------
    # Click events
    # ------------------------------------------------------------------

    def left_click(self):
        """Perform a left mouse-button click at the current cursor position."""
        pyautogui.click()

    def right_click(self):
        """Perform a right mouse-button click at the current cursor position."""
        pyautogui.rightClick()

    # ------------------------------------------------------------------
    # Scroll events
    # ------------------------------------------------------------------

    def scroll(self, amount):
        """
        Scroll the active window.

        Parameters
        ----------
        amount : int
            Positive → scroll up, negative → scroll down.
        """
        pyautogui.scroll(amount)
