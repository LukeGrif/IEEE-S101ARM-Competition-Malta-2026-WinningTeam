"""The simple pick-and-place tree, big blocks only (state_machine/simple_round.py), in an OpenCV window:

    ↻ round  →  [ check the table ]  →  [ pick and place ]
                 looks, the lists          one row per arm: check › plan › go to it › close › carry › release › home
                                           (the step it is on lit), its object, placed / missed so far

The running block is amber, the last one done green. Fed by core/telemetry.py events (published by
state_machine/simple_round.py): "simple" (block, status, info) and "simple_arm" (arm, step, object, placed, missed).
Only listens: drawing never blocks or stops an arm. show() must be called from the main thread (OpenCV).
"""
from __future__ import annotations

import threading
import time

import numpy as np

from core import telemetry

WINDOW = "Game 1 - Round status"    # the window's title
STEPS = ("check", "plan", "go to it", "close", "carry", "release", "home")
AMBER, GREEN, GREY, RED = (0, 170, 255), (80, 180, 80), (150, 150, 150), (60, 60, 220)
ARM_COLOUR = {"follower_pink": (180, 105, 255), "follower_blue": (230, 150, 60)}


class SimpleTreeView:
    def __init__(self, arms):
        self.arms = list(arms)
        self.lock = threading.Lock()
        self.blocks = {"check the table": {"status": "", "info": ""}, "pick and place": {"status": "", "info": ""}}
        self.arm = {a: {"step": "", "object": "", "placed": 0, "missed": 0, "since": time.monotonic()}
                    for a in self.arms}
        self.round = 0
        telemetry.subscribe(self._on_event)

    def _on_event(self, event):
        with self.lock:
            if event["kind"] == "simple":
                block = self.blocks.setdefault(event["block"], {"status": "", "info": ""})
                block["status"], block["info"] = event.get("status", ""), event.get("info", block["info"])
                if event["block"] == "check the table" and event.get("status") == "running":
                    self.round += 1
                    for other in self.blocks:
                        if other != "check the table":
                            self.blocks[other]["status"] = ""
            elif event["kind"] == "moved" and event.get("step") == "grasp" and event.get("arm") in self.arm:
                state = self.arm[event["arm"]]
                if state["step"] == "go to it":              # at the object: the gripper closes now
                    state["step"], state["since"] = "close", event["t"]
            elif event["kind"] == "simple_arm" and event.get("arm") in self.arm:
                state = self.arm[event["arm"]]
                if event.get("step") != state["step"]:
                    state["since"] = event["t"]
                state.update({k: event[k] for k in ("step", "object", "placed", "missed") if k in event})

    def _box(self, img, x, y, w, h, title, status, lines):
        colour = AMBER if status == "running" else GREEN if status == "done" else GREY
        cv2 = self.cv2
        cv2.rectangle(img, (x, y), (x + w, y + h), colour, -1 if status else 2)
        text_colour = (20, 20, 20) if status else (90, 90, 90)
        cv2.putText(img, title, (x + 12, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, text_colour, 2, cv2.LINE_AA)
        for i, line in enumerate(lines):
            cv2.putText(img, line, (x + 12, y + 56 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_colour, 1,
                        cv2.LINE_AA)

    def render(self):
        import cv2

        self.cv2 = cv2
        with self.lock:
            blocks = {k: dict(v) for k, v in self.blocks.items()}
            arms = {k: dict(v) for k, v in self.arm.items()}
            rnd = self.round
        img = np.full((150 + 70 * max(1, len(arms)), 980, 3), 245, np.uint8)
        cv2.putText(img, f"round {rnd}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 60), 2, cv2.LINE_AA)
        check, pick = blocks["check the table"], blocks["pick and place"]
        self._box(img, 150, 15, 300, 110, "check the table", check["status"], check["info"].split("\n")[:3])
        self._box(img, 520, 15, 440, 110, "pick and place", pick["status"], pick["info"].split("\n")[:3])
        cv2.arrowedLine(img, (455, 70), (515, 70), (90, 90, 90), 2, tipLength=0.3)
        cv2.putText(img, "again", (240, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1, cv2.LINE_AA)
        cv2.arrowedLine(img, (740, 128), (300, 128), (150, 150, 150), 1, tipLength=0.02)
        now = time.monotonic()
        for row, (arm, state) in enumerate(arms.items()):
            y = 180 + 70 * row
            cv2.putText(img, arm.replace("follower_", ""), (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        ARM_COLOUR.get(arm, (60, 60, 60)), 2, cv2.LINE_AA)
            x = 110
            for step in STEPS:
                on = state["step"] == step
                colour = AMBER if on else (215, 215, 215)
                (tw, _), _ = cv2.getTextSize(step, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(img, (x, y - 20), (x + tw + 16, y + 8), colour, -1)
                cv2.putText(img, step, (x + 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
                x += tw + 24
            other = state["step"] if state["step"] and state["step"] not in STEPS else ""
            colour = RED if other in ("missed", "stopped") else (60, 60, 60)
            tail = f"{other}  " if other else ""
            if state["step"]:
                tail += f"{now - state['since']:.0f} s"
            cv2.putText(img, tail, (x + 6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
            cv2.putText(img, f"{state['object'] or '-'}   placed {state['placed']}  missed {state['missed']}",
                        (110, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
        return img

    def show(self):
        import cv2

        if not getattr(self, "_window", False):          # a window that can be resized with the mouse
            self._window = True
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            img = self.render()
            cv2.resizeWindow(WINDOW, img.shape[1], img.shape[0])     # opened at the picture's own size
            cv2.imshow(WINDOW, img)
            return
        cv2.imshow(WINDOW, self.render())

    def close(self):
        telemetry.unsubscribe(self._on_event)
        try:
            import cv2

            cv2.destroyWindow(WINDOW)
        except Exception:                                     # noqa: BLE001 - closing a view never fails a game
            pass
