"""The run timer drawn in the top-right corner of every game's ZED camera window.

It counts from when `run_game.py` started the game (`start()`), or from this module's import when a game is run on
its own. `stamp(image)` draws the elapsed time (m:ss.s) on the picture in place and returns it.
"""
from __future__ import annotations

import time

_t0 = time.monotonic()


def start() -> None:
    """(Re)start the timer from now."""
    global _t0
    _t0 = time.monotonic()


def elapsed() -> float:
    """Seconds since start()."""
    return time.monotonic() - _t0


def text(seconds: float | None = None) -> str:
    """m:ss.s (h:mm:ss after an hour)."""
    s = elapsed() if seconds is None else max(0.0, seconds)
    m, sec = divmod(s, 60.0)
    if m >= 60:
        h, m = divmod(int(m), 60)
        return f"{h}:{m:02d}:{int(sec):02d}"
    return f"{int(m)}:{sec:04.1f}"


def stamp(image):
    """Draw the timer in the image's top-right corner (a dark box, white digits), sized to the picture's width."""
    import cv2

    if image is None or image.ndim < 2:
        return image
    h, w = image.shape[:2]
    label = text()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.6, w / 900)
    thick = max(2, round(scale * 2))
    (tw, th), base = cv2.getTextSize(label, font, scale, thick)
    pad = round(8 * scale)
    x1, y0 = w - pad, pad
    x0, y1 = x1 - tw - 2 * pad, y0 + th + base + 2 * pad
    colour = 255 if image.ndim == 2 else (255, 255, 255)
    cv2.rectangle(image, (x0, y0), (x1, y1), 0 if image.ndim == 2 else (0, 0, 0), -1)
    cv2.putText(image, label, (x0 + pad, y1 - pad - base), font, scale, colour, thick, cv2.LINE_AA)
    return image
