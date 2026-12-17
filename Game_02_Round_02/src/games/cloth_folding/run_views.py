"""The live views of a run with the real arms (fold-half, touch-corners): two windows, both updated from the main
thread while the arms work in their own threads.

  camera    the ZED's video with the latest look drawn over it (games/cloth_folding/live.py Looker: the cloths, their
            corners, the arms' outline left out of the look), each arm's corner (circle) -> target (cross), and each
            arm's step in a band above the picture
  sim       a PyBullet window (games/cloth_folding/sim/viewer.py): both arms at the joint angles they report, the cloth's outline
            as seen, each arm's corner and target, the planned TCP paths as dots

    views = RunViews(zed, s, grips, shared, lock, first_result, title="fold in half")
    views.add_path(arm, points)                 # planned TCP points (TABLE xyz), drawn as dots in the sim window
    views.loop(threads)                         # until the threads are done and q is pressed (or the window closed)

shared (written by the arm threads under `lock`): "joints" {arm: (q 5 rad, gripper 0-100)}, "step" {arm: text},
"targets" {arm: TABLE xy}. views.looker.latest() gives the newest look (its frame time), e.g. for a re-check.
Neither window can stop an arm: closing them only stops drawing.
"""
from __future__ import annotations

import argparse
import threading
import time

import numpy as np

COLOURS_BGR = {"follower_pink": (180, 105, 255), "follower_blue": (255, 160, 60)}
COLOURS_RGB = {"follower_pink": (1.0, 0.4, 0.7), "follower_blue": (0.25, 0.6, 1.0)}


def cloth_rgb(cloth):
    """A cloth's colour (its mean CIELAB as seen) as RGB 0..1, for drawing it."""
    import cv2

    L, a, b = cloth.lab
    lab = np.uint8([[[np.clip(L * 255.0 / 100.0, 0, 255), np.clip(a + 128.0, 0, 255), np.clip(b + 128.0, 0, 255)]]])
    bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0] / 255.0
    return [float(bgr[2]), float(bgr[1]), float(bgr[0])]


class SceneDrawing:
    """The looks in a PyBullet window: every cloth seen as a flat see-through tile in its own colour, and where the
    current drag or park wants the cloth as a green one. Each tile is made once and then only moved (one call per
    cloth), at most once every `every` s: PyBullet's debug lines and texts are slow, and their calls hold Python's
    lock, which stalled the thread sending the arms' moves (they jerked)."""

    SIZES = {"flat": (0.30, 0.30), "half": (0.30, 0.15), "quarter": (0.15, 0.15)}   # a tile per state, not per look

    def __init__(self, p, client, every=1.0, hold=5.0):
        self.p, self.c, self.every, self.hold = p, client, every, hold
        self.tiles, self.last, self.key, self.seen_at = {}, 0.0, None, {}

    def _tile(self, name, size, rgba):
        """The tile body for this name, (re)made only when its size (by state: SIZES; else rounded to 5 cm) changes:
        the measured size wobbles a few cm from look to look, and remaking a tile makes it blink."""
        p, c = self.p, self.c
        size = tuple(round(float(v) * 20.0) / 20.0 for v in size)
        old = self.tiles.get(name)
        if old is not None and old[1] == size:
            return old[0]
        if old is not None:
            p.removeBody(old[0], physicsClientId=c)
        shape = p.createVisualShape(p.GEOM_BOX, halfExtents=[size[0] / 2, size[1] / 2, 0.0015], rgbaColor=rgba,
                                    physicsClientId=c)
        body = p.createMultiBody(0, -1, shape, basePosition=[0, 0, -1], physicsClientId=c)
        self.tiles[name] = (body, tuple(size))
        return body

    def _place(self, body, centre, angle, z):
        q = self.p.getQuaternionFromEuler([0, 0, float(angle)])
        self.p.resetBasePositionAndOrientation(body, [float(centre[0]), float(centre[1]), z], q, physicsClientId=self.c)

    def draw(self, res, outline):
        from games.cloth_folding.drag import pose_from_corners

        key = (id(res), None if outline is None else tuple(np.round(np.asarray(outline, float).ravel(), 2)))
        if key == self.key or time.monotonic() - self.last < self.every:
            return
        self.key, self.last = key, time.monotonic()
        seen = set()
        for i, cloth in enumerate(res.cloths if res is not None else []):
            if cloth.corners_table is None:
                continue
            pose = pose_from_corners(cloth.corners_table)
            name = f"cloth {cloth.colour}" if cloth.colour else f"cloth {i}"
            if name in seen:
                name = f"{name} {i}"
            seen.add(name)
            self.seen_at[name] = time.monotonic()
            size = self.SIZES.get(cloth.state, pose.size)
            body = self._tile(name, size, [*cloth_rgb(cloth), 0.55])
            self._place(body, pose.centre, pose.angle, 0.003)
        for name, (body, _) in self.tiles.items():
            if name.startswith("cloth") and name not in seen and \
                    time.monotonic() - self.seen_at.get(name, 0.0) > self.hold:
                self._place(body, (0, 0), 0, -1.0)            # not seen for a while: out of sight
        if outline is not None:
            pose = pose_from_corners(np.asarray(outline, float))
            self._place(self._tile("target", pose.size, [0.1, 0.8, 0.1, 0.35]), pose.centre, pose.angle, 0.005)
        elif "target" in self.tiles:
            self._place(self.tiles["target"][0], (0, 0), 0, -1.0)


def calibrated_view_for(s, camera, log=print):
    """The top view from the camera calibration (tape.calibrated_view) when view.source is "calibration" and the
    camera is calibrated; None: the tape is found in the picture as before."""
    if s["view"].get("source", "calibration") != "calibration":
        return None
    try:
        from perception.cloth.tape import calibrated_view

        view = calibrated_view(s, camera.intrinsics())
    except Exception as error:               # noqa: BLE001 - then the tape found in the picture
        log(f"(the cloths' frame from the tape in the picture: {error})")
        return None
    if view is None:
        log("(no camera calibration: the cloths' frame from the tape in the picture)")
    return view


def table_to_image(view, xy):
    """TABLE xy [m] (n x 2) -> picture px, through the tape's top view (the inverse of TopView.mm_to_table)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    X, Y = view.size
    mm = np.column_stack([(xy[:, 1] - view.centre_table[1]) * 1000.0 + X / 2,
                          (xy[:, 0] - view.centre_table[0]) * 1000.0 + Y / 2])
    return view.mm_to_image(mm)


class RunViews:
    """sim_window: an object drawn instead of the PyBullet window (the twin's scene: games/cloth_folding/sim/twin.py);
    currents: a CurrentLog (current_view.py) shown in a window of its own; tape_every: how often the look
    finds the tape again [s]; headless: no windows (video: every loop's
    pictures written to this file instead: camera | scene over the current)."""

    def __init__(self, zed, s, grips, shared, lock, first_result=None, title="cloth folding", sim=True, log=print,
                 sim_window=None, currents=None, headless=False, video=None, tape_every=3.0):
        import queue

        from games.cloth_folding.current_view import CurrentLog
        from games.cloth_folding.live import Looker

        self.zed, self.s, self.grips, self.shared, self.lock, self.log = zed, s, grips, shared, lock, log
        self.window = f"{title}: camera (q closes when done)"
        self.current_window = f"{title}: current feedback"
        self.currents = currents if currents is not None else CurrentLog()
        self.headless, self.video, self.writer = headless, video, None
        self.requests = queue.Queue()                  # PyBullet calls asked for by other threads
        self.stop_event = threading.Event()            # q while running: the run stops, the arms go home
        try:                                 # the arms' outline from their joints (needs the camera calibration)
            from perception.arm_model import ArmModel

            model = ArmModel(s, intrinsics=zed.intrinsics())
            if not model.ready:
                log("the arms are not left out of the picture: no camera calibration (02_calibrate.py camera tape)")
        except Exception as error:           # noqa: BLE001 - the views work without it
            model = None
            log(f"the arms are not left out of the picture: {error}")
        self.looker = Looker(s, argparse.Namespace(tape_every=tape_every), model)
        fixed = calibrated_view_for(s, zed, log)
        if fixed is not None:                # the cloths' frame from the camera calibration: never looked for again
            self.looker.view, self.looker.tape_at = fixed, float("inf")
        if first_result is not None:
            self.looker.view = first_result.view
        self.sim = sim_window

    def add_path(self, arm, points):
        if self.sim is not None:
            pts = [np.asarray(p, float) for p in points]
            self.requests.put(lambda: self.sim.add_path(arm, pts))

    def clear_paths(self):
        if self.sim is not None and hasattr(self.sim, "clear_paths"):
            self.requests.put(self.sim.clear_paths)

    def loop(self, threads):
        """Show the windows until every thread has finished and q is pressed (or the camera window is closed);
        headless: until the threads have finished."""
        import cv2

        from games.cloth_folding.live import _label, draw_arms
        from games.cloth_folding.view import draw_image

        if not self.headless:
            cv2.namedWindow(self.window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(self.window, 1280, 800)
            cv2.namedWindow(self.current_window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(self.current_window, 900, 420)
        shown = not self.headless
        while True:
            running = any(t.is_alive() for t in threads)
            while not self.requests.empty():
                try:
                    self.requests.get_nowait()()
                except Exception as error:    # noqa: BLE001 - a drawing call must not stop the run
                    self.log(f"(view: {error})")
            with self.lock:
                joints = {a: (list(q), g) for a, (q, g) in self.shared["joints"].items()}
                steps = dict(self.shared["step"])
                targets = dict(self.shared.get("targets", {}))
                grips = dict(self.shared.get("grips", self.grips))
                fingers = dict(self.shared.get("fingers", {}))
                fixed_view = self.shared.get("fixed_view")
                outline = self.shared.get("target_outline")
                phase = self.shared.get("phase", "")
            if self.sim is not None:
                self.sim.update(joints, targets)
            want = self.looker.idle()
            image, cloud = self.zed.grab(depth=want)
            if image is None:
                continue
            if want:
                self.looker.submit(image, cloud, joints, time.monotonic())
            res, taken, took, error = self.looker.latest()
            # not into the simulator's own scene (the twin's window): its camera photographs that scene, and saw the
            # tile of the cloth as last seen (flat) over the cloth folded since: every fold looked flat after it
            if self.sim is not None and getattr(self, "scene", None) is not False \
                    and getattr(self.sim, "twin", None) is None \
                    and getattr(self.sim, "p", None) is not None and getattr(self.sim, "c", None) is not None:
                try:                                    # the cloths seen and where they should go, in PyBullet too
                    if getattr(self, "scene", None) is None:
                        self.scene = SceneDrawing(self.sim.p, self.sim.c)
                    self.scene.draw(res, outline)
                except Exception as error:              # noqa: BLE001 - a drawing must not stop the run
                    self.log(f"(PyBullet drawing: {error})")
                    self.scene = False
            out = image.copy() if res is None else draw_image(image, res)
            model = self.looker.model
            if model is not None and model.ready:
                draw_arms(out, model.mask(joints, image.shape))
            view = res.view if res is not None and res.view is not None else self.looker.view
            # the planned points (corners, the fingers' aim, the targets) through the view they were seen with: the
            # arms over the tape shift each new look's view, which would move fixed points on the screen
            view = fixed_view or view
            if view is not None:
                if outline is not None:                  # where a drag wants the cloth
                    px = table_to_image(view, outline).astype(np.int32)
                    cv2.polylines(out, [px], True, (255, 255, 255), 3, cv2.LINE_AA)
                    cv2.polylines(out, [px], True, (40, 200, 40), 1, cv2.LINE_AA)
                for arm, g in grips.items():
                    c = COLOURS_BGR.get(arm, (255, 255, 255))
                    a = table_to_image(view, [g.corner])[0]
                    cv2.circle(out, (int(a[0]), int(a[1])), 10, c, 3, cv2.LINE_AA)       # the corner seen
                for arm, xy in fingers.items():                  # where the fixed finger is aimed (inside it)
                    c = COLOURS_BGR.get(arm, (255, 255, 255))
                    b = table_to_image(view, [xy])[0]
                    cv2.circle(out, (int(b[0]), int(b[1])), 7, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(out, (int(b[0]), int(b[1])), 5, c, -1, cv2.LINE_AA)
                    _label(out, "finger", (int(b[0]) + 9, int(b[1]) + 5), c, 0.5)
                for arm, xy in targets.items():
                    c = COLOURS_BGR.get(arm, (255, 255, 255))
                    b = table_to_image(view, [xy])[0]
                    cv2.drawMarker(out, (int(b[0]), int(b[1])), c, cv2.MARKER_CROSS, 26, 3, cv2.LINE_AA)
                    if arm in grips:
                        a = table_to_image(view, [grips[arm].corner])[0]
                        cv2.arrowedLine(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), c, 2, cv2.LINE_AA,
                                        tipLength=0.05)
            band = np.full((34 * (len(steps) + 2) + 8, out.shape[1], 3), 30, np.uint8)
            _label(band, phase, (15, 30), (255, 255, 255), 0.85)
            for i, (arm, text) in enumerate(steps.items()):
                _label(band, f"{arm.replace('follower_', '')}: {text}", (15, 64 + 34 * i),
                       COLOURS_BGR.get(arm, (255, 255, 255)), 0.8)
            age = "" if taken is None else f"   (look every {took:.2f} s, {time.monotonic() - taken:.1f} s old)"
            _label(band, (("STOPPING (q): arms going home" if self.stop_event.is_set() else
                           "running (q: stop, arms home)") if running
                          else "done" + ("" if self.headless else ": q closes the windows"))
                   + age + (f"   {error}" if error else ""), (15, 64 + 34 * len(steps)), (200, 200, 200), 0.6)
            camera = np.vstack([band, out])
            plot = self.currents.draw(900, 420)
            if self.video:
                self._write(camera, plot)
            if shown:
                from monitor.clock import stamp

                cv2.imshow(self.window, stamp(camera))
                cv2.imshow(self.current_window, plot)
            key = cv2.waitKey(1) & 0xFF if not self.headless else 255
            if running and key in (ord("q"), 27) and not self.stop_event.is_set():
                self.stop_event.set()
                self.log("q: stopping: grippers open, arms home, then limp")
            closed = shown and cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1
            if closed:
                shown = False                # stop drawing; the arms go on
            if not running and (self.headless or key in (ord("q"), 27) or not shown):
                break
        if not self.headless:
            cv2.destroyAllWindows()

    def _write(self, camera, plot):
        """One video frame: the camera (with the band) and the scene from behind the arms, the current under them."""
        import cv2

        h = 540
        cam = cv2.resize(camera, (int(camera.shape[1] * h / camera.shape[0]), h))
        parts = [cam]
        if self.sim is not None and hasattr(self.sim, "picture"):
            now = time.monotonic()           # the scene drawn at most every 1.5 s (the renderer holds Python's lock)
            if getattr(self, "_scene", None) is None or now - self._scene[0] > 1.5:
                self._scene = (now, self.sim.picture((720, h)))
            parts.append(self._scene[1])
        top = np.hstack(parts)
        plot = cv2.resize(plot, (top.shape[1], int(plot.shape[0] * top.shape[1] / plot.shape[1])))
        frame = np.vstack([top, plot])
        if self.writer is None:
            self.writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), 4.0,
                                          (frame.shape[1], frame.shape[0]))
            self.size = (frame.shape[1], frame.shape[0])
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        self.writer.write(frame)

    def close(self):
        self.looker.close()
        if self.writer is not None:
            self.writer.release()
            self.log(f"video: {self.video}")
        if self.sim is not None:
            self.sim.close()
