"""Live views of the rice-pour round: nothing here talks to the arms.

    StateView        an OpenCV window of the round's STATE MACHINE: the states in order, the current one lit with its
                     time, done / failed / skipped ones, each arm's job and what it holds, the round time (from the
                     start signal), the last warning. Fed by core/telemetry.py "rice" events (round.py publishes them).
    log_grasp        one row per grasp in outputs/grasp_log.csv, the format monitor/grasp_view.py reads.
    centred_meshes   copies of the cup / bowl STLs centred on their own axis (the PyBullet view places a mesh by its
                     origin; the rice STLs are not centred).
    annotate         draws on a camera picture: each object's arm, its grasp point, drop-off / regrasp spots, status.

The PyBullet view (monitor/pybullet_view.py), the grasp view (monitor/grasp_view.py) and the event log
(monitor/event_log.py) listen to the same events.
"""
import csv
import struct
import threading
import time

import numpy as np

from core import paths, telemetry

STATES = ["DETECT", "VALIDATE", "ASSIGN", "REPOSITION", "PLAN", "GRASP", "VERIFY", "TRANSPORT", "POUR", "PUT_DOWN",
          "FINISH"]
WINDOW = "rice pour: state machine"
ARM_BGR = {"follower_pink": (180, 105, 255), "follower_blue": (255, 140, 0)}
BG, INK = (250, 250, 248), (40, 40, 40)


def text(img, s, org, colour=INK, scale=0.5, thick=1):
    import cv2

    cv2.putText(img, s, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def text_width(s, scale=0.5, thick=1):
    import cv2

    return cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]


def pill(img, x, y, label, fill, ink=INK, scale=0.45, border=None, pad=7, h=22):
    """A filled label box at (x, y); returns its right edge."""
    import cv2

    w = text_width(label, scale) + 2 * pad
    cv2.rectangle(img, (x, y), (x + w, y + h), fill, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x, y), (x + w, y + h), border or tuple(max(0, c - 60) for c in fill), 1, cv2.LINE_AA)
    text(img, label, (x + pad, y + h - 7), ink, scale)
    return x + w


def wrap(s, width, scale=0.4):
    """Words of s in lines no wider than width pixels."""
    lines, line = [], ""
    for word in s.split():
        candidate = f"{line} {word}".strip()
        if line and text_width(candidate, scale) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return lines + ([line] if line else [])


def ago(seconds):
    return f"{seconds:.1f} s" if seconds < 60 else f"{seconds / 60:.0f} min"


class StateView:
    """The round's state machine, live. show() from the main thread (it is also pumped during moves)."""

    def __init__(self, arms):
        self.arms, self.lock = list(arms), threading.Lock()
        self.reset()
        telemetry.subscribe(self.on_event)

    def reset(self):
        self.status = {s: "pending" for s in STATES}
        self.current, self.entered, self.t0 = None, time.monotonic(), time.monotonic()
        self.jobs = {a: "" for a in self.arms}
        self.holding = {a: "" for a in self.arms}
        self.result, self.warning, self.history, self.started, self.ended = "", "", [], False, None

    def on_event(self, e):
        if e["kind"] != "rice":
            return
        with self.lock:
            what = e.get("what")
            if what == "round":                         # a new round is being prepared (or starts unprepared)
                self.reset()
            elif what == "go":                          # the start signal: the round's time counts from here
                self.t0, self.started = e["t"], True
            elif what == "state":
                if self.current and self.status.get(self.current) == "running":
                    self.status[self.current] = "done"
                self.current, self.entered = e["state"], e["t"]
                self.status[e["state"]] = "running"
            elif what == "skip":
                self.status[e["state"]] = "skipped"
            elif what == "fail":
                self.status[e["state"]] = "failed"
                self.warning = e.get("why", "")
            elif what == "warn":
                self.warning = e.get("why", "")
            elif what == "arm":
                self.jobs[e["arm"]] = e.get("job", self.jobs.get(e["arm"], ""))
                self.holding[e["arm"]] = e.get("holding", self.holding.get(e["arm"], ""))
            elif what == "result":
                if self.current and self.status.get(self.current) == "running":
                    self.status[self.current] = "done" if e["result"] == "SUCCESS" else "failed"
                self.result, self.ended = e["result"], e["t"]
            if what in ("state", "fail", "warn", "result"):
                self.history.insert(0, (e["t"], e.get("state") or e.get("result") or "", e.get("why", "")))
                del self.history[14:]

    def render(self):
        import cv2

        colours = {"pending": (225, 225, 225), "running": (60, 190, 255), "done": (120, 200, 120),
                   "failed": (90, 90, 230), "skipped": (240, 240, 240)}
        w, h = 1180, 520
        img = np.full((h, w, 3), BG, np.uint8)
        with self.lock:
            now = time.monotonic()
            text(img, "rice pour: state machine", (16, 28), scale=0.7, thick=2)
            clock = (f"round {(self.ended or now) - self.t0:5.1f} s" if self.started
                     else "waiting for the start (Enter)")
            text(img, clock + (f"   result: {self.result}" if self.result else ""),
                 (w - 380, 28), scale=0.6, thick=2, colour=(30, 120, 30) if self.result == "SUCCESS" else INK)
            x, y = 16, 60
            for s in STATES:
                label = s.replace("_", " ").lower()
                if s == self.current and self.status[s] == "running":
                    label += f" {now - self.entered:.0f}s"
                x = pill(img, x, y, label, colours[self.status[s]],
                         border=(0, 120, 220) if s == self.current else None) + 6
                if x > w - 140:
                    x, y = 16, y + 32
            y += 50
            for arm in self.arms:
                cv2.rectangle(img, (16, y - 16), (28, y - 4), ARM_BGR.get(arm, INK), -1)
                text(img, f"{arm}: {self.jobs.get(arm) or '-'}   holding: {self.holding.get(arm) or 'nothing'}",
                     (36, y), scale=0.55)
                y += 28
            if self.warning:
                for line in wrap(f"last problem: {self.warning}", w - 40, 0.5)[:3]:
                    text(img, line, (16, y), colour=(40, 40, 200), scale=0.5)
                    y += 22
            y += 10
            text(img, "history", (16, y), scale=0.5, thick=2)
            for t, what, why in self.history:
                y += 20
                if y > h - 10:
                    break
                text(img, f"{ago(now - t):>8}  {what}  {why}"[:150], (16, y), scale=0.42)
        return img

    def show(self):
        import cv2

        if threading.current_thread() is not threading.main_thread():
            return
        cv2.imshow(WINDOW, self.render())
        cv2.waitKey(1)

    def close(self):
        import cv2

        telemetry.unsubscribe(self.on_event)
        try:
            cv2.destroyWindow(WINDOW)
        except Exception:                               # noqa: BLE001 - no window
            pass


def log_grasp(arm, kind, plan, reached_q, grasped, current_ma, to_table):
    """A row in outputs/grasp_log.csv, the columns monitor/grasp_view.py shows. plan: pouring.plan_grasp;
    reached_q: the measured joints at the grasp [rad]; to_table: 4 x 4 arm -> TABLE (for target_x/y/z)."""
    try:
        from planning.kinematics import grasp_pose, reach_frame

        target = np.asarray(plan["grasp"], float)
        planned_q = dict(plan["steps"])["grasp"][-1]
        planned, tilt = grasp_pose(planned_q)
        reached, _ = grasp_pose(reached_q)
        along, across = reach_frame(target)
        parts = lambda v: (1000 * float((v - target)[:2] @ along), 1000 * float((v - target)[:2] @ across),
                           1000 * float((v - target)[2]))
        joints = np.degrees(np.asarray(reached_q, float) - np.asarray(planned_q, float))
        table = (to_table @ np.array([*target, 1.0]))[:3]
        path = paths.OUTPUTS / "grasp_log.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.is_file()
        with path.open("a", newline="") as handle:
            out = csv.writer(handle)
            if new:
                out.writerow(["time", "arm", "object", "posture", "reach_cm", "target_x", "target_y", "target_z",
                              "planned_along_mm", "planned_across_mm", "planned_z_mm", "reached_along_mm",
                              "reached_across_mm", "reached_z_mm", "pan_deg", "lift_deg", "elbow_deg",
                              "wrist_flex_deg", "wrist_roll_deg", "grasped", "current_ma"])
            out.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), arm, f"rice {kind}",
                          "top-down" if tilt < 45 else "level", round(100 * float(np.linalg.norm(target[:2])), 1),
                          *np.round(table, 4), *np.round(parts(planned), 1), *np.round(parts(reached), 1),
                          *np.round(joints, 2), int(bool(grasped)), round(float(current_ma), 1)])
        return parts(reached)
    except Exception as error:                          # noqa: BLE001 - a log must never stop an arm
        print(f"  grasp log failed ({error})")
        return None


def centred_meshes(stls):
    """{kind: STL path} -> {kind: a copy centred on its axis in x / y, standing on z = 0} (outputs/rice_meshes/)."""
    from hardware.gripper import _stl_vertices

    out_dir = paths.OUTPUTS / "rice_meshes"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for kind, stl in stls.items():
        if stl is None:
            continue
        target = out_dir / f"{kind}_centred.stl"
        if not target.is_file() or target.stat().st_mtime < stl.stat().st_mtime:
            v = _stl_vertices(stl)
            shift = np.array([(v[:, 0].max() + v[:, 0].min()) / 2, (v[:, 1].max() + v[:, 1].min()) / 2, v[:, 2].min()])
            tris = (v - shift).reshape(-1, 3, 3)
            with target.open("wb") as f:
                f.write(b"rice pour centred mesh".ljust(80, b" "))
                f.write(struct.pack("<I", len(tris)))
                for t in tris:
                    f.write(struct.pack("<3f", 0.0, 0.0, 0.0))
                    f.write(struct.pack("<9f", *t.ravel()))
                    f.write(b"\x00\x00")
        out[kind] = str(target)
    return out


def show_scene(sim, rnd, meshes):
    """The PyBullet view's scene: the cup and the bowl (centred_meshes) where the round has them."""
    if not rnd.objects:
        return
    sim.scene([{"stl": meshes[k], "colour": "white" if k == "cup" else "orange",
                "xyz": [float(o["xy"][0]), float(o["xy"][1]), 0.0]}
               for k, o in rnd.objects.items() if o.get("xy") is not None and meshes.get(k)])


def annotate(canvas, cam, marks, status):
    """Draw on a camera picture (BGR): marks [(TABLE xyz, label, BGR)] (grasp points, drop-off / regrasp spots,
    each object's arm) and status lines at the top. cam: perception.camera.Camera (TABLE -> pixel)."""
    import cv2

    for xyz, label, colour in marks:
        try:
            u, v = (int(round(c)) for c in cam.project(np.asarray(xyz, float))[0])
        except Exception:                               # noqa: BLE001 - off the picture
            continue
        cv2.drawMarker(canvas, (u, v), colour, cv2.MARKER_CROSS, 18, 2)
        cv2.putText(canvas, label, (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)
    for i, line in enumerate(status):
        cv2.putText(canvas, line, (12, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(canvas, line, (12, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return canvas


def grasp_mark(plan, to_table, label, colour):
    """A mark (TABLE xyz, label, BGR) at a grasp plan's grasp point."""
    xyz = (to_table @ np.array([*np.asarray(plan["grasp"], float), 1.0]))[:3]
    return xyz, label, colour
