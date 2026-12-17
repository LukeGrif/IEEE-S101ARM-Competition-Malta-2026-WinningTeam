"""The live view of the cloth perception: the ZED's video at its own frame rate, the latest look drawn over it.

    python run_game.py cloth_folding live                    # arms read (they hold their pose) and left out
    python run_game.py cloth_folding live --arms teleop      # this program drives the followers from their leaders
    python run_game.py cloth_folding live --arms none        # no arms connected

The camera is read in this (the main) thread, every frame shown at once. The perception runs in a thread of its own on
the newest frame it is given: when it finishes, it takes the next frame, and its result is drawn over every frame
after it until the next one is ready (its age is shown). The ZED computes depth only for the frames the perception
takes (the NEURAL depth is what limits the frame rate). The tape is looked for every --tape-every seconds; between
those the last top view is used (the tape does not move).

The arms: their joint angles (perception/arm_model.py JointFeed) give their outline in the picture
(ArmModel.mask), drawn as a grey outline; the perception leaves those pixels out (perception.py detect exclude).

Keys: q / Esc quit, f full screen on / off, t the top view on / off, a the arms' outline on / off, s save the frame
(image + depth, outputs/cloth_frames) and print what was found. The window can be resized with the mouse.
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from monitor.clock import stamp

WINDOW = "cloth folding: perception (q quit, f full screen, t top view, a arms, s save)"
ARM_BGR = (200, 200, 200)


class Looker:
    """The perception in a background thread: submit(image, cloud, joints) when idle(); latest() -> (result, the
    time its frame was taken, how long it took)."""

    def __init__(self, s, args, model):
        self.s, self.args, self.model = s, args, model
        self.view, self.tape_at = None, -1e9
        self.job, self.result, self.taken, self.took, self.error = None, None, None, 0.0, ""
        self.lock = threading.Condition()
        self.stop = False
        self.thread = threading.Thread(target=self._run, name="cloth-perception", daemon=True)
        self.thread.start()

    def idle(self):
        with self.lock:
            return self.job is None

    def submit(self, image, cloud, joints, taken):
        with self.lock:
            self.job = (image, cloud, joints, taken)
            self.lock.notify()

    def latest(self):
        with self.lock:
            return self.result, self.taken, self.took, self.error

    def close(self):
        with self.lock:
            self.stop = True
            self.lock.notify()
        self.thread.join(timeout=3.0)

    def _run(self):
        from games.cloth_folding import analyse

        while True:
            with self.lock:
                while self.job is None and not self.stop:
                    self.lock.wait()
                if self.stop:
                    return
                image, cloud, joints, taken = self.job
            start = time.monotonic()
            try:
                exclude = self.model.mask(joints, image.shape) if (self.model is not None and joints) else None
                find = self.view is None or start - self.tape_at >= self.args.tape_every
                result = analyse(image, cloud, self.s, self.view, exclude=exclude, find=find)
                if find:
                    self.tape_at = start
                if result.view is not None and result.tape_found:
                    self.view = result.view
                error = ""
            except Exception as exc:                 # noqa: BLE001 - shown on the picture, the video goes on
                result, error = None, f"{type(exc).__name__}: {exc}"[:90]
            with self.lock:
                if result is not None or error:
                    self.result = result if result is not None else self.result
                    self.taken, self.took, self.error = taken, time.monotonic() - start, error
                self.job = None


def draw_arms(out, mask):
    """The arms' outline (what the perception leaves out) on the picture."""
    if mask is None or not mask.any():
        return
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (40, 40, 40), 4, cv2.LINE_AA)
    cv2.drawContours(out, contours, -1, ARM_BGR, 2, cv2.LINE_AA)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        _label(out, "arm (left out)", (x + 4, y + 18), ARM_BGR)


def _label(img, text, org, colour=(255, 255, 255), scale=0.55):
    org = (int(org[0]), int(org[1]))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)
