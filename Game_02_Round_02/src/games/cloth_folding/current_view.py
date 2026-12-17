"""The current feedback of a run, as a picture: every touch down (fingertips onto the table, the cloth under them)
and every grip, per arm, against time.

    log = CurrentLog()
    log.add(arm, "touch", rise={"shoulder_lift": 12, ...}, threshold=60)    # one reading: mA over the baseline
    log.event(arm, "contact -> up 1 mm")                                   # a mark on the arm's trace
    picture = log.draw(900, 420)                                           # BGR

Each arm has a panel: its motors' current above the baseline taken as the touch started [mA] (shoulder lift, elbow,
wrist flex; the gripper's current while it closes), the threshold the contact is called at (a dashed line), and the
moments something was decided (contact, pressed, gripped, released) as labelled ticks. The last log.window seconds
are shown. Both the real arms' and the simulated ones' readings come through here (workflow.py touch / grip).
"""
from __future__ import annotations

import math
import threading
import time

import cv2
import numpy as np

MOTOR_BGR = {"shoulder_lift": (60, 170, 255), "elbow_flex": (90, 200, 90), "wrist_flex": (230, 120, 60),
             "gripper": (200, 90, 200)}
ARM_BGR = {"follower_pink": (180, 105, 255), "follower_blue": (255, 160, 60)}


class CurrentLog:
    def __init__(self, window=40.0):
        self.window = window
        self.lock = threading.Lock()
        self.t0 = time.monotonic()
        self.readings = {}            # arm -> [(t, kind, {motor: mA over baseline}, threshold)]
        self.events = {}              # arm -> [(t, text)]

    def add(self, arm, kind, rise, threshold=None, at=None):
        """at: when it was read (time.monotonic()); default now."""
        with self.lock:
            self.readings.setdefault(arm, []).append(((time.monotonic() if at is None else at) - self.t0, kind,
                                                      {k: float(v) for k, v in rise.items()}, threshold))

    def event(self, arm, text):
        with self.lock:
            self.events.setdefault(arm, []).append((time.monotonic() - self.t0, text))

    def draw(self, width=900, height=420):
        with self.lock:
            arms = sorted(set(self.readings) | set(self.events) | {"follower_pink", "follower_blue"})
            readings = {a: list(self.readings.get(a, [])) for a in arms}
            events = {a: list(self.events.get(a, [])) for a in arms}
        now = time.monotonic() - self.t0
        out = np.full((height, width, 3), 250, np.uint8)
        panel_h = height // len(arms)
        for k, arm in enumerate(arms):
            self._panel(out, arm, readings[arm], events[arm], now, 0, k * panel_h, width, panel_h)
        return out

    def _panel(self, out, arm, readings, events, now, x0, y0, w, h):
        left, right, top, bottom = 58, 10, 26, 22
        t_lo, t_hi = max(0.0, now - self.window), max(now, self.window)
        recent = [r for r in readings if r[0] >= t_lo]
        values = [v for r in recent for v in r[2].values()]
        thresholds = [r[3] for r in recent if r[3] is not None]
        hi = max([100.0, *values, *(t * 1.3 for t in thresholds)])
        lo = min([-50.0, *values])
        tick = next(t for t in (25, 50, 100, 200, 250, 500, 1000, 2000, 5000) if (hi - lo) / t <= 6)
        hi, lo = math.ceil(hi / tick) * tick, math.floor(lo / tick) * tick
        X = lambda t: int(x0 + left + (t - t_lo) / max(t_hi - t_lo, 1e-6) * (w - left - right))
        Y = lambda v: int(y0 + top + (hi - v) / max(hi - lo, 1e-6) * (h - top - bottom))
        cv2.rectangle(out, (x0 + left, y0 + top), (x0 + w - right, y0 + h - bottom), (225, 225, 225), 1)
        cv2.putText(out, f"{arm}: current over the touch's start [mA]", (x0 + 8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, ARM_BGR.get(arm, (60, 60, 60)), 1, cv2.LINE_AA)
        for v in np.arange(lo, hi + 1e-9, tick):
            cv2.putText(out, f"{v:.0f}", (x0 + 6, Y(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1,
                        cv2.LINE_AA)
        cv2.line(out, (X(t_lo), Y(0)), (X(t_hi), Y(0)), (200, 200, 200), 1)
        # one trace per motor; a gap of over 1 s splits it (touches are separate)
        for motor, colour in MOTOR_BGR.items():
            pts = [(r[0], r[2][motor]) for r in recent if motor in r[2]]
            run = []
            for (t, v), nxt in zip(pts, pts[1:] + [(None, None)]):
                run.append((X(t), Y(v)))
                if nxt[0] is None or nxt[0] - t > 1.0:
                    if len(run) > 1:
                        cv2.polylines(out, [np.array(run, np.int32)], False, colour, 2, cv2.LINE_AA)
                    elif run:
                        cv2.circle(out, run[0], 2, colour, -1)
                    run = []
        for t0, kind, _, thr in recent:
            if thr is not None:
                for xx in range(X(t0), min(X(t0) + 6, x0 + w - right), 3):
                    cv2.line(out, (xx, Y(thr)), (xx + 1, Y(thr)), (40, 40, 220), 1)
        row_end = []                  # each label row's right end: a label goes on the first row it fits in
        for t, text in events:
            if t < t_lo:
                continue
            x = X(t)
            width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0] + 8
            row = next((k for k, end in enumerate(row_end) if x > end), len(row_end))
            if row == len(row_end):
                row_end.append(0)
            row_end[row] = x + width
            cv2.line(out, (x, y0 + top), (x, y0 + h - bottom), (90, 90, 90), 1)
            cv2.putText(out, text, (x + 3, y0 + top + 12 + 13 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 40, 40), 1,
                        cv2.LINE_AA)
        lx = x0 + w - right - 330
        for i, (motor, colour) in enumerate(MOTOR_BGR.items()):
            cv2.line(out, (lx + i * 85, y0 + h - 8), (lx + i * 85 + 14, y0 + h - 8), colour, 2)
            cv2.putText(out, motor.split("_")[0], (lx + i * 85 + 18, y0 + h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (60, 60, 60), 1, cv2.LINE_AA)
        cv2.putText(out, f"{t_lo:.0f}-{t_hi:.0f} s", (x0 + left, y0 + h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (120, 120, 120), 1, cv2.LINE_AA)
