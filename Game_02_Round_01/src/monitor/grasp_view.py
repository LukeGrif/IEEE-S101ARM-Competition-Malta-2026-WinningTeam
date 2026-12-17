"""The grasp-numbers window: per arm, how its grasps went (outputs/grasp_log.csv, a row per grasp written by
src/rice_pour/views.py log_grasp), updated as the game runs.

    view = GraspView(["follower_pink", "follower_blue"])
    view.show()                      # in the main loop (OpenCV window): reloads the file when it changes
    view.close()

Per arm:
  table      per posture (level, top-down, all): grasps, held, and the mean offsets in mm of the planned and the
             reached grasp point from the object (along: + beyond, - short; across: + left; z: + high), with the
             spread (sd) of the reached ones, and the joints' mean |error| (how far they stopped from their target)
  scatter    each grasp's reached point seen from above (across -> right, along -> up), the object's centre at the
             cross: green dot = held, red x = missed; the last 5 bigger; the ring is 5 mm (the planner's tolerance)
  z strip    the same grasps' height error
  joints     each joint's mean |error| [deg]: large and steady = the motor does not reach its target (sag)
How to read it: the reached points are where the motors say the gripper went. Tight round 0 but grasps still miss:
the error is outside these numbers (the camera's object position, the base, the joint offsets); a cluster away from
0 or big joint errors: the arm.
"""
from __future__ import annotations

import csv
import time

import cv2
import numpy as np

WINDOW = "grasp numbers"
FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = (250, 250, 248)
INK, MUTED, GRID = (40, 40, 40), (130, 130, 130), (222, 222, 222)
HELD, MISSED = (70, 150, 60), (60, 60, 205)          # status: good / critical (with shape: dot / x)
ARM_BGR = {"follower_pink": (180, 105, 255), "follower_blue": (255, 140, 0)}
JOINTS = ("pan_deg", "lift_deg", "elbow_deg", "wrist_flex_deg", "wrist_roll_deg")
RANGE = 20.0                                         # the scatter's half width [mm]


def text(img, s, org, colour=INK, scale=0.45, thick=1):
    cv2.putText(img, s, (int(org[0]), int(org[1])), FONT, scale, colour, thick, cv2.LINE_AA)


def width(s, scale=0.45, thick=1):
    return cv2.getTextSize(s, FONT, scale, thick)[0][0]


class GraspView:
    def __init__(self, arms, path=None, size=(1400, 860)):
        from core.paths import OUTPUTS

        self.arms = list(arms)
        self.path = path or OUTPUTS / "grasp_log.csv"
        self.w, self.h = size
        self.rows, self.mtime, self.checked = [], None, 0.0
        self.started = time.strftime("%Y-%m-%d %H:%M:%S")        # rows from now on: this run
        self.window = False
        self.picture, self.dirty = None, True

    # ------------------------------------------------------------------------------------------ data
    def _load(self):
        now = time.monotonic()
        if now - self.checked < 0.5:
            return
        self.checked = now
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return
        if mtime == self.mtime:
            return
        try:
            with self.path.open(newline="") as handle:
                rows = []
                for r in csv.DictReader(handle):
                    try:
                        rows.append({**r, **{k: float(r[k]) for k in (
                            "planned_along_mm", "planned_across_mm", "planned_z_mm", "reached_along_mm",
                            "reached_across_mm", "reached_z_mm", *JOINTS)}, "grasped": int(r["grasped"])})
                    except (KeyError, ValueError, TypeError):
                        continue                              # a line being written, or an older format
        except OSError:
            return
        self.rows, self.mtime, self.dirty = rows, mtime, True

    # ------------------------------------------------------------------------------------------ drawing
    def render(self):
        self._load()
        img = np.full((self.h, self.w, 3), BG, np.uint8)
        rows = self.rows
        run = sum(r["time"] >= self.started for r in self.rows)
        text(img, "Grasp numbers", (16, 30), INK, 0.7, 2)
        text(img, f"every grasp in outputs/grasp_log.csv: {len(rows)} grasps ({run} this run)", (210, 30), MUTED,
             0.5)
        col = self.w // max(1, len(self.arms))
        for i, arm in enumerate(self.arms):
            x0 = i * col
            if i:
                cv2.line(img, (x0, 46), (x0, self.h - 10), GRID, 1)
            self._arm(img, arm, [r for r in rows if r["arm"] == arm], x0 + 16, 50, col - 32)
        text(img, "Offsets: where the motors say the grasp point went, from the object's centre as the camera saw it "
                  "(along + beyond / - short, across + left, z + high). Near 0 but missing: camera, base or joint "
                  "offsets. Off-centre cluster or big joint errors: the arm.", (16, self.h - 14), MUTED, 0.38)
        return img

    def _arm(self, img, arm, rows, x, y, w):
        held = sum(r["grasped"] for r in rows)
        cv2.rectangle(img, (x, y + 4), (x + 14, y + 24), ARM_BGR.get(arm, MUTED), -1)
        text(img, arm, (x + 22, y + 21), INK, 0.6, 2)
        if rows:
            text(img, f"held {held}/{len(rows)} ({100 * held / len(rows):.0f}%)", (x + 200, y + 21), INK, 0.55, 1)
        else:
            text(img, "no grasps yet", (x + 200, y + 21), MUTED, 0.55)
            return

        # table
        ty = y + 50
        heads = ["posture", "n", "held", "planned (along, across, z)", "reached mean (sd)", "joints |err|"]
        xs = [x, x + 80, x + 115, x + 175, x + 365, x + w - 85]
        for hx, hs in zip(xs, heads):
            text(img, hs, (hx, ty), MUTED, 0.4)
        groups = [(p, [r for r in rows if r["posture"] == p]) for p in sorted({r["posture"] for r in rows})]
        groups.append(("all", rows))
        for k, (name, rs) in enumerate(groups):
            if not rs:
                continue
            yy = ty + 22 + 20 * k
            mean = lambda key: float(np.mean([r[key] for r in rs]))
            sd = lambda key: float(np.std([r[key] for r in rs]))
            h = sum(r["grasped"] for r in rs)
            planned = f"{mean('planned_along_mm'):+.1f}, {mean('planned_across_mm'):+.1f}, {mean('planned_z_mm'):+.1f}"
            reached = (f"{mean('reached_along_mm'):+.1f} ({sd('reached_along_mm'):.1f}), "
                       f"{mean('reached_across_mm'):+.1f} ({sd('reached_across_mm'):.1f}), "
                       f"{mean('reached_z_mm'):+.1f} ({sd('reached_z_mm'):.1f})")
            joints = float(np.mean([np.mean([abs(r[j]) for j in JOINTS]) for r in rs]))
            bold = 2 if name == "all" else 1
            for hx, s in zip(xs, [name, str(len(rs)), f"{h} ({100 * h / len(rs):.0f}%)", planned, reached,
                                  f"{joints:.1f} deg"]):
                text(img, s, (hx, yy), INK, 0.4, bold)

        # scatter: across -> x, along -> up
        top = ty + 22 + 20 * len(groups) + 20
        size = min(w - 190, self.h - top - 200)
        cx, cy = x + 40 + size // 2, top + 20 + size // 2
        scale = size / (2 * RANGE)
        text(img, "reached grasp point seen from above [mm]", (x, top + 8), INK, 0.45)
        for mm in range(-int(RANGE), int(RANGE) + 1, 5):
            p = int(mm * scale)
            cv2.line(img, (cx + p, cy - size // 2), (cx + p, cy + size // 2), GRID, 1)
            cv2.line(img, (cx - size // 2, cy - p), (cx + size // 2, cy - p), GRID, 1)
            if mm % 10 == 0:
                text(img, f"{mm:+d}", (cx + p - 10, cy + size // 2 + 16), MUTED, 0.35)
                text(img, f"{mm:+d}", (cx - size // 2 - 30, cy - p + 4), MUTED, 0.35)
        cv2.circle(img, (cx, cy), int(5 * scale), MUTED, 1, cv2.LINE_AA)
        cv2.drawMarker(img, (cx, cy), INK, cv2.MARKER_CROSS, 14, 1)
        text(img, "beyond", (cx - 22, cy - size // 2 - 6), MUTED, 0.35)
        text(img, "short", (cx - 18, cy + size // 2 + 30), MUTED, 0.35)
        text(img, "left", (cx + size // 2 + 6, cy + 4), MUTED, 0.35)
        last = rows[-5:]
        for r in rows:
            u = int(np.clip(cx + r["reached_across_mm"] * scale, cx - size // 2, cx + size // 2))
            v = int(np.clip(cy - r["reached_along_mm"] * scale, cy - size // 2, cy + size // 2))
            recent = any(r is q for q in last)
            self._mark(img, (u, v), r["grasped"], 6 if recent else 4, recent)
        mu = (int(cx + np.mean([r["reached_across_mm"] for r in rows]) * scale),
              int(cy - np.mean([r["reached_along_mm"] for r in rows]) * scale))
        cv2.drawMarker(img, mu, INK, cv2.MARKER_DIAMOND, 12, 2)

        # legend
        lx, ly = cx + size // 2 + 50, top + 40
        self._mark(img, (lx, ly), 1, 5, False)
        text(img, "held", (lx + 12, ly + 5), INK, 0.4)
        self._mark(img, (lx, ly + 22), 0, 5, False)
        text(img, "missed", (lx + 12, ly + 27), INK, 0.4)
        cv2.drawMarker(img, (lx, ly + 44), INK, cv2.MARKER_DIAMOND, 12, 2)
        text(img, "mean", (lx + 12, ly + 49), INK, 0.4)
        cv2.circle(img, (lx, ly + 66), 6, MUTED, 1, cv2.LINE_AA)
        text(img, "5 mm", (lx + 12, ly + 71), INK, 0.4)
        text(img, "bigger: last 5", (lx - 6, ly + 93), MUTED, 0.38)
        if last:
            r = last[-1]
            lines = ["last grasp:", r.get("object", "")[:24], r["posture"],
                     "held" if r["grasped"] else "missed",
                     f"along {r['reached_along_mm']:+.0f}", f"across {r['reached_across_mm']:+.0f}",
                     f"z {r['reached_z_mm']:+.0f} mm"]
            for k, s in enumerate(lines):
                text(img, s, (lx - 6, ly + 125 + 17 * k), INK if k else MUTED, 0.38)

        # z strip
        zy = cy + size // 2 + 58
        text(img, "height error z [mm]", (x, zy - 14), INK, 0.45)
        cv2.line(img, (cx - size // 2, zy + 10), (cx + size // 2, zy + 10), GRID, 1)
        for mm in range(-int(RANGE), int(RANGE) + 1, 10):
            p = cx + int(mm * scale)
            cv2.line(img, (p, zy + 4), (p, zy + 16), GRID, 1)
            text(img, f"{mm:+d}", (p - 10, zy + 32), MUTED, 0.35)
        rng = np.random.default_rng(0)                       # a little vertical jitter so equal values show
        for r in rows:
            u = int(np.clip(cx + r["reached_z_mm"] * scale, cx - size // 2, cx + size // 2))
            self._mark(img, (u, zy + 10 + int(rng.integers(-5, 6))), r["grasped"], 4, False)

        # joints: mean |error| bars, one axis from 0
        jy = zy + 52
        text(img, "joints: mean |stop error| [deg]", (x, jy), INK, 0.45)
        means = [float(np.mean([abs(r[j]) for r in rows])) for j in JOINTS]
        top_deg = max(2.0, max(means) * 1.2)
        bw = (w - 60) // len(JOINTS)
        for k, (j, value) in enumerate(zip(JOINTS, means)):
            bx = x + 10 + k * bw
            length = int((bw - 70) * value / top_deg)
            cv2.rectangle(img, (bx + 60, jy + 12), (bx + 60 + max(length, 1), jy + 24), (150, 150, 150), -1)
            text(img, j[:-4].replace("_", " "), (bx, jy + 23), MUTED, 0.37)
            text(img, f"{value:.1f}", (bx + 64 + length, jy + 23), INK, 0.37)

    @staticmethod
    def _mark(img, at, held, r, recent):
        colour = HELD if held else MISSED
        if held:
            if recent:
                cv2.circle(img, at, r + 2, BG, -1, cv2.LINE_AA)
            cv2.circle(img, at, r, colour, -1, cv2.LINE_AA)
        else:
            cv2.drawMarker(img, at, colour, cv2.MARKER_TILTED_CROSS, 2 * r + 2, 2 if recent else 1, cv2.LINE_AA)
        if recent:
            cv2.circle(img, at, r + 4, INK, 1, cv2.LINE_AA)

    def show(self):
        """Draw the window (redrawn only when the file changed)."""
        self._load()
        if not self.window:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            self.window = True
        if self.dirty or self.picture is None:
            self.picture, self.dirty = self.render(), False
            cv2.imshow(WINDOW, self.picture)

    def close(self):
        if self.window:
            try:
                cv2.destroyWindow(WINDOW)
            except cv2.error:
                pass
