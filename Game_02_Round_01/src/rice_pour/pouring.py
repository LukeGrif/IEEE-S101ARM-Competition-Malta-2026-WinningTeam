"""Rice pouring (Game 2, Round 1): the parts the round (round.py) and the pose recording (poses.py) share.

    settings()            config/rice_pour.yaml, with the recorded pour poses (config/rice_pour_positions.yaml)
    BowlCupCamera         the ZED + the bowl / cup YOLO model: where both stand in the TABLE frame
    choose_option         which arm takes the cup, which the bowl (the recorded option needing the fewest moves)
    plan_grasp            the cup level from the side, the bowl by its rim from above
    plan_place / plan_carry / plan_put_downs     collision-checked moves with an object held
    do_grasp / do_place / pour                   the moves themselves

Everything that holds an object moves in a straight line in joint space between level poses: the gripper's pitch
(shoulder_lift + elbow_flex + wrist_flex) and roll stay as they are, so the cup does not tilt on the way.
"""
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

from core import arms as arm_config
from core import config as yaml_config
from core import paths

FOLLOWERS = ("follower_pink", "follower_blue")
ROLL = 4                                           # wrist_roll in the 5 arm joints
# rim grasps: deg round the rim from the point on the line base -> object centre (0, the ideal), tried in order
FINAL_RIM_SIDES = (0, 20, -20, 40, -40)
ANY_RIM_SIDES = FINAL_RIM_SIDES + (90, -90, 135, -135, 180)      # moving an object: any side of its rim
FIXED_FACE = 0.030           # the fixed jaw's inner face from the grasp point, along the jaws' closing line [m]


# ---------------------------------------------------------------------------------------------- q: stop
STOP = threading.Event()        # set by q (KeyWatcher): the next motor command raises Stopped


class Stopped(Exception):
    """q was pressed: whatever was moving stops (raised from the next motor command, see remember_commands)."""


def stop_sleep(seconds):
    """time.sleep that ends with Stopped when q is pressed."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if STOP.is_set():
            raise Stopped()
        time.sleep(min(0.05, max(0.0, end - time.monotonic())))


class KeyWatcher:
    """While a round runs: q (no Enter needed) sets STOP. Restores the terminal afterwards. message: what q does (the
    runner's own stop)."""

    def __init__(self, message="(q = STOP: the arms hold still where they are)"):
        self.message = message

    def __enter__(self):
        self.fd, self.done = None, threading.Event()
        if sys.stdin.isatty():
            import termios
            import tty

            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
            self.thread = threading.Thread(target=self._watch, daemon=True)
            self.thread.start()
            print("(q = STOP: the arms stop, the grippers open after 1 s, both go home)")
        return self

    def _watch(self):
        import select

        while not self.done.is_set():
            ready, _, _ = select.select([self.fd], [], [], 0.1)
            if ready and os.read(self.fd, 1).lower() == b"q":       # straight from the terminal: no buffering
                print("\nq: STOPPING", flush=True)
                STOP.set()

    def __exit__(self, *exc):
        self.done.set()
        if self.fd is not None:
            import termios

            self.thread.join()
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
        return False


# ---------------------------------------------------------------------------------------------- settings
POSITIONS_FILE = paths.POSES_FILE          # the positions recorded by pose_pink.py / pose_blue.py
POSITIONS_COMMENT = """Rice pour: the positions recorded by teleop (pose_pink.py, pose_blue.py), one option per cup arm.
Joint angles in degrees (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll), as read_joints_rad gives
them. cup.pour_start: the cup arm where the pour starts (the recorded pose with the cup upright); cup.pour_roll_deg:
the wrist roll the pour turns to; bowl.hold: the bowl arm meanwhile; bowl.flip: true = the bowl was held with the
MOVING jaw inside (as the round grasps it). Written by the pose scripts; the settings are in rice_pour.yaml."""


def settings() -> dict:
    """config/rice_pour.yaml, with the recorded positions (POSITIONS_FILE) as "options"."""
    data = yaml_config.load_copy(paths.RICE_POUR_FILE)
    data["options"] = (yaml_config.load_copy(POSITIONS_FILE, {}, required=False) or {}).get("options") or {}
    return data


def save_option(cup_arm: str, option: dict) -> None:
    """Save one option to POSITIONS_FILE (the settings file is never rewritten)."""
    data = yaml_config.load_copy(POSITIONS_FILE, {}, required=False) or {}
    data["options"] = dict(data.get("options") or {})
    data["options"][f"cup_{cup_arm}"] = option
    yaml_config.save(POSITIONS_FILE, data, comment=POSITIONS_COMMENT)
    print(f"saved option cup_{cup_arm} to {POSITIONS_FILE.relative_to(paths.ROOT)}")


def other_arm(arm: str) -> str:
    return next(a for a in FOLLOWERS if a != arm)


def deg(q):
    return [round(math.degrees(float(v)), 2) for v in q]


def rad(q):
    return [math.radians(float(v)) for v in q]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------------------------------------- camera
def find_weights(choice) -> Path:
    """The bowl / cup model: config `weights`, a path in the game folder (models/pouring.pt)."""
    path = Path(choice)
    path = path if path.is_absolute() else paths.ROOT / path
    if not path.is_file():
        raise SystemExit(f"no bowl / cup model at {path}: copy the trained weights (best.pt) there "
                         "(README.txt, 'The model')")
    return path


def fit_circle(xy):
    """Least-squares circle through points (N x 2): (centre, radius)."""
    a = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    b = (xy ** 2).sum(axis=1)
    (cx, cy, c), *_ = np.linalg.lstsq(a, b, rcond=None)
    return np.array([cx, cy]), math.sqrt(max(c + cx * cx + cy * cy, 0.0))


def high_points(cloud, polygon, to_table):
    """TABLE-frame depth points of a full-frame polygon that lie ABOVE the table (5 mm .. 40 cm): on a thin bowl the
    smooth inside gives stray depth (often under the table), its rim still gives real points; these are those."""
    import cv2

    mask = np.zeros(cloud.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(polygon).astype(np.int32)], 1)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    pts = cloud[mask.astype(bool)].astype(np.float64)
    pts = pts[np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0.10) & (pts[:, 2] < 2.0)]
    table = pts @ to_table[:3, :3].T + to_table[:3, 3]
    return table[(table[:, 2] > 0.005) & (table[:, 2] < 0.40)], len(pts)


def rim_from_depth(high, outline_xy=None, max_apart=0.015):
    """Rim circle from the depth points above the table (high_points): the top 12 mm of them (below their 95th
    percentile + 3 mm) are the rim; a circle fitted to those. None with fewer than 30, a radius out of 1.5..20 cm, or
    a centre more than 5 cm from the outline's. Returns {"xy", "radius", "top", "points"}."""
    if len(high) < 30:
        return None
    top = float(np.percentile(high[:, 2], 95))
    rim = high[(high[:, 2] > top - 0.012) & (high[:, 2] < top + 0.003)][:, :2]
    if len(rim) < 30:
        return None
    centre, radius = fit_circle(rim)
    keep = np.abs(np.linalg.norm(rim - centre, axis=1) - radius) <= 0.01
    if keep.sum() >= 30:
        centre, radius = fit_circle(rim[keep])
    if not 0.015 < radius < 0.20 or (outline_xy is not None and np.linalg.norm(centre - outline_xy) > max_apart):
        return None
    return {"xy": centre, "radius": radius, "top": top, "points": len(rim)}


def rim_from_outline(polygon, cam, rim_z):
    """An object's centre and rim radius WITHOUT depth (a thin bowl or cup has no usable depth inside): the camera ray
    of every pixel of its outline (full-frame polygon) meets the plane Z = rim_z (TABLE frame); seen from above the
    outline is the rim, so a circle fitted to those points is the rim (points more than 1 cm off it dropped, refitted).
    Returns {"xy", "radius"} or None."""
    from perception.camera import resample_outline

    outline = resample_outline(np.asarray(polygon, float), step=2.0)
    pts = np.array([cam.ray_to_plane(u, v, rim_z)[:2] for u, v in outline])
    if len(pts) < 12:
        return None
    centre, radius = fit_circle(pts)
    keep = np.abs(np.linalg.norm(pts - centre, axis=1) - radius) <= 0.01
    if keep.sum() >= 12:
        centre, radius = fit_circle(pts[keep])
    return {"xy": centre, "radius": radius}


class BowlCupCamera:
    """ZED + the pouring YOLO model: the bowl and the cup in the TABLE frame, from their outlines (see
    rim_from_outline); rim heights from object_heights()."""

    def __init__(self, weights, conf, camera_id=0, serial=None, show=True, depth_mode="QUALITY"):
        import pyzed.sl as sl
        from ultralytics import YOLO

        from calibration.camera import camera_to_table
        from perception.camera import Camera, camera_intrinsics

        self.sl, self.conf, self.show = sl, conf, show
        self.to_table = camera_to_table()
        if self.to_table is None:
            raise SystemExit("the camera is not calibrated (calibration/camera.yaml): python calibrate.py in <repo>/calibration")
        weights = find_weights(weights)
        print(f"bowl/cup model: {weights}")
        self.model = YOLO(str(weights))
        self.names = self.model.names
        init = sl.InitParameters()
        init.camera_resolution = sl.RESOLUTION.HD720
        init.camera_fps = 15
        init.depth_mode = getattr(sl.DEPTH_MODE, depth_mode)
        init.coordinate_units = sl.UNIT.METER
        init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
        if serial is not None:
            init.set_from_serial_number(serial)
        else:
            init.set_from_camera_id(camera_id)
        self.zed = sl.Camera()
        status = self.zed.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            raise SystemExit(f"could not open the ZED camera: {status}")
        self.image, self.cloud, self.runtime = sl.Mat(), sl.Mat(), sl.RuntimeParameters()
        _, cloud = self.grab()
        self.cam = Camera(self.to_table, camera_intrinsics(self.zed, cloud))   # pixel ray <-> TABLE frame
        self.debug = {}
        print(f"camera {self.to_table[2, 3]:.3f} m above the table (config/calibration/camera.yaml)")


    def grab(self):
        import cv2

        sl = self.sl
        while self.zed.grab(self.runtime) != sl.ERROR_CODE.SUCCESS:
            time.sleep(0.01)
        self.zed.retrieve_image(self.image, sl.VIEW.LEFT)
        self.zed.retrieve_measure(self.cloud, sl.MEASURE.XYZRGBA)
        return cv2.cvtColor(self.image.get_data(), cv2.COLOR_BGRA2BGR), self.cloud.get_data()[..., :3]

    def detect(self, frame, cloud, heights):
        """{"bowl"/"cup": {xy, radius, top}} of the most confident detection of each, and the picture with them drawn.
        heights[name]: its rim height (STL / config), or None: then the rim height from its depth points above the
        table (their 95th percentile), else its fallback_height."""
        import cv2

        h, w = frame.shape[:2]                       # the camera's whole view (no ROI: a tall cup is not cut off)
        x0 = y0 = 0
        result = self.model.predict(frame, imgsz=max(w, h), conf=self.conf, verbose=False)[0]
        canvas = frame.copy()
        best = {}
        if result.masks is not None:
            for polygon, cls, conf in zip(result.masks.xy, result.boxes.cls.int().tolist(), result.boxes.conf.tolist()):
                name = str(self.names[cls]).lower()
                if name in heights and len(polygon) >= 3 and conf > best.get(name, (0.0, None))[0]:
                    best[name] = (conf, np.asarray(polygon, float) + [x0, y0])
        found = {}
        for name, (conf, polygon) in best.items():
            colour = (0, 200, 255) if name == "cup" else (255, 120, 0)
            cv2.polylines(canvas, [np.rint(polygon).astype(np.int32)], True, colour, 2)
            high, total = high_points(cloud, polygon, self.to_table)
            depth_top = float(np.percentile(high[:, 2], 95)) if len(high) >= 30 else None
            rim_z = heights[name] or depth_top or self.fallback[name]
            o = rim_from_outline(polygon, self.cam, rim_z)
            if o is not None and not 0.015 < o["radius"] < 0.20:
                o = None
            d = rim_from_depth(high, None if o is None else o["xy"], self.max_apart)
            # config `locate`: "outline" (the thin bowl: its depth is unreliable) or "depth" (the tall cup: its
            # outline also has its side wall in it): the rim's depth points when they agree with the outline within
            # max_apart, else the outline
            if self.locate.get(name) == "outline":
                d_used = None
            else:
                d_used = d
            m = ({"xy": d_used["xy"], "radius": d_used["radius"]} if d_used is not None
                 else None if o is None else {"xy": o["xy"], "radius": o["radius"]})
            if m is None:
                self.debug[name] = f"{name}: no rim circle (outline or depth); {len(high)} of {total} depth points above the table"
                continue
            m["top"] = rim_z
            m["depth_top"] = depth_top                # the highest real depth points (None: too few)
            found[name] = m
            fmt = lambda r: "none" if r is None else f"({r['xy'][0]:+.3f}, {r['xy'][1]:+.3f}) r {r['radius']:.3f}"
            self.debug[name] = (f"{name}: centre ({m['xy'][0]:+.3f}, {m['xy'][1]:+.3f}) m from "
                                f"{'the rim depth' if d_used is not None else 'the OUTLINE'} | rim depth {fmt(d)}"
                                + (f" ({d['points']} pts, top {d['top']:.3f} m)" if d is not None else "")
                                + f" | outline {fmt(o)} at {rim_z:.3f} m | {len(high)} of {total} depth points above the table")
            centre_px = self.cam.project([*m["xy"], rim_z])[0]
            cv2.circle(canvas, tuple(int(v) for v in centre_px), 5, colour, -1)
            cv2.putText(canvas, f"{name} {conf:.2f} ({m['xy'][0]:+.3f}, {m['xy'][1]:+.3f})",
                        tuple(int(v) for v in polygon.min(axis=0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
        return found, canvas

    def look(self, frames=6, heights=None, fallback=None, locate=None, max_apart=0.015, quiet=False):
        """The bowl and the cup over several frames (median of each value); None for one not seen in half of them.
        heights: {"cup": rim height, "bowl": rim height} [m] (object_heights()). quiet: nothing printed (the looks
        while waiting for the start, one frame each)."""
        import cv2

        seen = {"bowl": [], "cup": []}
        self.debug, self.fallback = {}, fallback or {"cup": 0.15, "bowl": 0.06}
        self.locate, self.max_apart = locate or {}, max_apart
        for _ in range(max(1, frames)):
            frame, cloud = self.grab()
            found, canvas = self.detect(frame, cloud, heights)
            for name in seen:
                if name in found:
                    seen[name].append(found[name])
            if self.show:
                from monitor.clock import stamp

                cv2.imshow("rice pour", stamp(canvas))
                cv2.waitKey(1)
        if not quiet:
            for line in self.debug.values():
                print(f"  [camera] {line}")
        return {name: median_of(items, frames) for name, items in seen.items()}

    def close(self):
        self.zed.close()


def median_of(items, frames):
    """One object over `frames` frames (items: what each frame that saw it measured): the median of each value, or
    None when fewer than half the frames saw it."""
    if len(items) * 2 < max(1, frames):
        return None
    tops = [m["depth_top"] for m in items if m.get("depth_top") is not None]
    return {"xy": np.median([m["xy"] for m in items], axis=0),
            "radius": float(np.median([m["radius"] for m in items])),
            "top": float(np.median([m["top"] for m in items])),
            "depth_top": float(np.median(tops)) if tops else None}


def find_stl(kind, c):
    """The object's STL: config `stl`, else the first models/objects/*<kind>*.stl (any case), else None."""
    if c.get("stl"):
        path = paths.ROOT / c["stl"]
        if not path.is_file():
            raise SystemExit(f"{kind}: STL {path} not found (config/rice_pour.yaml {kind}.stl)")
        return path
    hits = sorted(p for p in paths.OBJECTS_DIR.iterdir() if p.suffix.lower() == ".stl" and kind in p.name.lower())
    return hits[0] if hits else None


def stl_shape(path):
    """(height, rim radius, width at the bottom, width at the top) [m] of an object standing as in its STL (mm or m).
    Widths: the short side of the smallest rectangle round the bottom / top ring, so a handle does not count."""
    from hardware.gripper import _min_rect_size, _stl_vertices

    v = _stl_vertices(path)
    v = v / (1000.0 if np.ptp(v[:, 2]) > 1.0 else 1.0)
    z = v[:, 2] - v[:, 2].min()
    height = float(z.max())
    bottom = _min_rect_size(v[z <= 0.003][:, :2])[0]
    top = _min_rect_size(v[z >= height - 0.003][:, :2])[0]
    return height, top / 2, bottom, top


def sizes(objects, cfg):
    """Each object's rim radius and height (and the cup's level-grasp opening): from its STL (models/objects/*cup*.stl,
    *bowl*.stl, or config `stl`), else config's radius/height, else (null) the camera's, else the fallbacks."""
    from hardware.gripper import open_command

    for kind in ("cup", "bowl"):
        c, o = cfg[kind], objects[kind]
        stl = find_stl(kind, c)
        if stl is not None:
            height, radius, bottom, top = stl_shape(stl)
            o["radius"], o["top"], o["stl"] = radius, height, stl.name
            if kind == "cup":
                at = c.get("grasp_height") or height * c["grasp_fraction"]
                width = bottom + (top - bottom) * at / height          # straight taper between the two rings
                o["open"] = open_command(width, margin=c["open_margin"])
                o["grasp_height"] = at
            continue
        o["radius"] = c.get("radius") or o.get("radius") or c["fallback_radius"]
        o["top"] = c.get("height") or o.get("top") or c["fallback_height"]
        if kind == "cup":
            o["grasp_height"] = c.get("grasp_height") or o["top"] * c["grasp_fraction"]
    return objects


def object_heights(cfg):
    """{"cup": h, "bowl": h}: each object's height (its rim) [m]: STL, else config height, else None (the camera's)."""
    out = {}
    for kind in ("cup", "bowl"):
        c = cfg[kind]
        stl = find_stl(kind, c)
        out[kind] = stl_shape(stl)[0] if stl is not None else c.get("height")
    return out


def look(camera, cfg, frames=None, **extra):
    """The camera's bowl and cup over cfg["frames"] frames (or `frames`): {"cup" / "bowl": {...} or None}. extra:
    passed on to the camera's look (quiet; round.LiveCamera: since)."""
    return camera.look(frames or cfg["frames"], object_heights(cfg),
                       {k: cfg[k]["fallback_height"] for k in ("cup", "bowl")},
                       {k: cfg[k]["locate"] for k in ("cup", "bowl")}, cfg["max_apart"], **extra)


def print_objects(objects):
    for k, o in objects.items():
        extra = f", STL {o['stl']}" if o.get("stl") else ""
        if k == "cup":
            extra += f", level grasp at {o['grasp_height'] * 100:.1f} cm" + (f" open {o['open']:.0f}" if "open" in o else "")
        print(f"{k}: table ({o['xy'][0]:+.3f}, {o['xy'][1]:+.3f}) m, rim radius {o['radius']:.3f}, "
              f"height {o['top']:.3f}{extra}")


# ---------------------------------------------------------------------------------------------- who takes what
def drop_offs(objects, option):
    """[(kind, carrier)] of the objects on the other arm's side for this option (moved to the middle first)."""
    return [(k, nearest_arm(objects[k]["xy"])) for k in ("bowl", "cup")
            if nearest_arm(objects[k]["xy"]) != option[f"{k}_arm"]]


def choose_option(objects, options, cfg, robots):
    """The recorded option to play: fewest drop-offs first, then one carrying the bowl (not the cup) to the drop-off,
    then the arms nearest their objects; one whose drop-off cannot be planned is skipped."""
    bases = arm_config.bases()
    ranked = []
    for key, option in (options or {}).items():
        if not option:
            continue
        cost = sum(float(np.linalg.norm(objects[k]["xy"] - [bases[option[f"{k}_arm"]]["x"], bases[option[f"{k}_arm"]]["y"]]))
                   for k in ("cup", "bowl"))
        moves = drop_offs(objects, option)
        # fewest drop-offs; then the BOWL carried rather than the cup (low and steady); then the shortest reach
        ranked.append((len(moves), sum(kind == "cup" for kind, _ in moves), cost, key, option))
    if not ranked:
        raise SystemExit("no recorded pouring option: python pose_pink.py, python pose_blue.py")
    for n, _, cost, key, option in sorted(ranked, key=lambda r: r[:3]):
        spots = {}
        try:
            for kind, carrier in drop_offs(objects, option):
                spots[kind] = plan_drop_off(robots, objects, cfg, kind, carrier)
        except RuntimeError as exc:
            print(f"option {key}: the drop-off cannot be done ({exc})")
            continue
        print(f"option {key}: cup -> {option['cup_arm']}, bowl -> {option['bowl_arm']}, {n} drop-off(s)")
        return option, spots
    raise RuntimeError("no option whose drop-off can be planned")


def plan_drop_off(robots, objects, cfg, kind, carrier):
    """The handoff point (config/arms.yaml handoff.points, nearest the object first, free of the other object) where
    `carrier` can put the object down: its rim grasp and the put-down both planned. RuntimeError when none."""
    moving = moving_grasp(robots, carrier, kind, objects, cfg)
    other = objects["bowl" if kind == "cup" else "cup"]
    need = (footprint(kind, objects, cfg) + footprint("bowl" if kind == "cup" else "cup", objects, cfg)
            + cfg["avoid_margin"] + 0.005)
    error = None
    for point in sorted(arm_config.handoff_points(), key=lambda p: np.linalg.norm(np.asarray(p) - objects[kind]["xy"])):
        point = np.asarray(point, float)
        if np.linalg.norm(point - other["xy"]) < need:
            continue
        try:
            plan_place(carrier, moving["steps"][-1][1][-1], kind, objects, moving, point, cfg)
            return point
        except RuntimeError as exc:
            error = exc
    raise RuntimeError(f"{carrier} cannot put the {kind} down on any handoff point ({error})")


# ---------------------------------------------------------------------------------------------- planning
def to_arm(arm, xyz):
    return (arm_config.arm_from_table(arm) @ np.array([*xyz, 1.0]))[:3]


def rim_roll(grasp_xy, centre_xy, flip, offset_deg=0.0):
    """Top-down wrist roll that puts the jaws across the rim wall at grasp_xy (arm frame), the fixed finger inside
    (flip=False) or outside (flip=True); the roll convention of planning/planner.finger_points."""
    outward = np.asarray(grasp_xy) - np.asarray(centre_xy)
    axis = math.atan2(outward[1], outward[0]) + (math.pi if flip else 0.0)
    return wrap(axis - math.atan2(grasp_xy[1], grasp_xy[0]) + math.radians(offset_deg))


def in_limits(roll, low, high):
    """roll or roll +- 2 pi inside [low, high], or None."""
    for r in (roll, roll + 2 * math.pi, roll - 2 * math.pi):
        if low <= r <= high:
            return r
    return None


def rim_z(top, c):
    """Top-down grasp point height: config fingertip_height (the fingertips this high above the table, as set), else
    the fingertips grip_depth below the rim; never under 1.2 cm over the table."""
    from hardware.gripper import tip_below_grasp

    if c.get("fingertip_height") is not None:
        return float(c["fingertip_height"]) + tip_below_grasp()
    return max(top + tip_below_grasp() - c["grip_depth"], tip_below_grasp() + 0.012)


FINGER_THICK = 0.008         # a finger plate's thickness [m]


def footprint(kind, objects, cfg):
    """An object's radius with a gripper on it [m]: its rim radius + the fixed jaw outside it (fixed_jaw_gap + the
    finger + 5 mm). Used wherever objects are kept apart or are obstacles: the bowl is gripped from outside."""
    return objects[kind]["radius"] + cfg[kind]["fixed_jaw_gap"] + FINGER_THICK + 0.005


def new_world(arm, start_q, objects, kind, gripper_open, cfg=None, margin=0.0):
    """A planning world for `arm` with the OTHER object as an obstacle (its footprint with cfg, else its radius)."""
    from planning.planner import add_column
    from planning.sim import World

    world = World([], list(start_q), gui=False, arm=arm, calibration_path=arm_config.follower_calibration(arm),
                  gripper_open=gripper_open / 100.0)
    world.other_body = None
    other = objects["bowl" if kind == "cup" else "cup"]
    if other.get("xy") is not None:
        o = to_arm(arm, [*other["xy"], 0.0])
        okind = "bowl" if kind == "cup" else "cup"
        radius = footprint(okind, objects, cfg) if cfg else other["radius"] + 0.005
        world.other_body = add_column(world, o[0], o[1], radius + margin, max(float(other["top"]), 0.01) + margin)
    return world


def try_plans(world, start_q, candidates, posture, seed=0):
    """The first candidate (roll, steps, extra) with a plan: (roll, plans, extra), or (None, error, None)."""
    from planning.planner import plan_sequence

    error = None
    for roll, steps, extra in candidates:
        q0 = list(start_q)
        q0[ROLL] = roll
        world.set_start(q0)
        try:
            return roll, plan_sequence(world, q0, steps, seed, postures={label: [posture] for label, *_ in steps}), extra
        except RuntimeError as exc:
            error = exc
    return None, error, None


def plan_grasp(arm, start_q, kind, objects, cfg, *, how, roll=None, sides=FINAL_RIM_SIDES, hold_roll=None,
               recorded_flip=True, heights=None, seed=0):
    """Plan one arm's grasp of the cup or the bowl from start_q (radians).
    how "level": the cup from the side, the gripper level at wrist roll `roll`, cup.grasp_height first and 5 mm higher
        at a time up to cup.max_grasp_height (steps "pre", "grasp", "lift").
    how "rim": top-down on the rim (steps "above", "grasp", "lift"), at each of `sides` (deg round the rim, 0 = nearest
        the arm), the fixed finger inside the wall, then outside. With hold_roll (the recorded hold pose's roll),
        "hold_roll" is that roll, turned 180 deg when the jaws are on the other side of the wall than recorded_flip,
        so the object ends up at the hold pose where it was when recorded; a grasp whose hold roll is outside the
        wrist's limits is skipped.
    Returns {"how", "roll", "flip", "hold_roll", "grasp": grasp point (arm frame), "centre": object centre xy (arm
    frame), "steps": [(label, path)]}; raises RuntimeError when nothing can be planned."""
    c = cfg[kind]
    obj = objects[kind]
    centre = to_arm(arm, [*obj["xy"], 0.0])[:2]
    reach = centre / max(np.linalg.norm(centre), 1e-9)
    level_open = obj.get("open", c["open"])
    world = new_world(arm, start_q, objects, kind, level_open if how == "level" else c["rim_open"], cfg)
    if how == "level":
        world.level_tolerance_deg = c["level_tolerance_deg"]      # fingers level: they close at the planned height
    try:
        low, high = world.roll_limits()
        candidates = []
        if how == "level":
            rolls = [roll] if roll is not None else [math.pi / 2, -math.pi / 2]     # jaws closing sideways
            rolls = [r for r in (in_limits(r, low, high) for r in rolls) if r is not None]
            if not rolls:
                raise RuntimeError(f"{arm}: wrist roll {math.degrees(roll):.0f} deg outside its limits")
            gxy = centre - reach * c["centre_offset"]
            if heights is None:                          # the final grasp: grasp_height (93 mm), up to max_grasp_height
                low_z = obj.get("grasp_height") or c["grasp_height"]
                heights = np.arange(low_z, max(low_z, c["max_grasp_height"]) + 1e-6, 0.005)
            for r in rolls:
                for z in heights:
                    off = c["grasp_z_offset"]                # per arm ({arm: m}) or one value for both
                    aim = z + float(off.get(arm, 0.0) if isinstance(off, dict) else off)   # the jaws end lower
                    # from cup.approach back first; where the arm cannot start that far back (a cup near its own
                    # base), from cup.approach_near (2026-11-26: at 8 cm a cup at x 0.25 had no grasp, at 5 cm it had)
                    backs = [float(c["approach"])] + [float(v) for v in (c.get("approach_near") or [])
                                                      if float(v) < float(c["approach"])]
                    for back in backs:
                        steps = [("pre", [*(gxy - reach * back), aim]),
                                 ("grasp", [*gxy, aim], c["grasp_tolerance"]), ("lift", [*gxy, aim + c["lift"]])]
                        candidates.append((r, steps, (False, None, np.array([*gxy, aim]))))
            posture = "horizontal"
        else:
            z = rim_z(obj["top"], c)
            # the MOVING jaw inside, the FIXED jaw just outside the wall (fixed_jaw_gap off it): on the line from the
            # arm's base to the centre, the grasp point is FIXED_FACE - gap inside the rim; the moving jaw closes
            # outwards onto the wall's inside
            inset = FIXED_FACE - c["fixed_jaw_gap"]
            for flip in (True,):
                for side in sides:
                    ang = math.atan2(-reach[1], -reach[0]) + math.radians(side)
                    gxy = centre + max(obj["radius"] - inset, 0.0) * np.array([math.cos(ang), math.sin(ang)])
                    rim = centre + obj["radius"] * np.array([math.cos(ang), math.sin(ang)])
                    r = in_limits(rim_roll(rim, centre, flip, c.get("roll_offset_deg", 0.0)), low, high)
                    if r is None:
                        continue
                    use = None
                    if hold_roll is not None:
                        if flip == recorded_flip:
                            use = in_limits(hold_roll, low, high)
                        else:
                            use = in_limits(hold_roll + math.pi, low, high)
                            use = in_limits(hold_roll - math.pi, low, high) if use is None else use
                        if use is None:
                            continue
                    steps = [("above", [*gxy, z + c["above"]]), ("grasp", [*gxy, z]),
                             ("lift", [*gxy, z + c.get("rim_lift", c["lift"])])]
                    candidates.append((r, steps, (flip, use, np.array([*gxy, z]))))
            posture = "down"
        if not candidates:
            why = ""
            if how == "rim" and hold_roll is not None and in_limits(hold_roll, low, high) is None:
                why = (f": the recorded hold pose has the wrist at {math.degrees(hold_roll):+.0f} deg, outside "
                       f"{math.degrees(low):+.0f} .. {math.degrees(high):+.0f} (record it again with the wrist turned "
                       f"the other way round: pose_pink.py / pose_blue.py)")
            raise RuntimeError(f"{arm}: no {how} {kind} grasp inside the wrist's limits{why}")
        r, plans, extra = try_plans(world, start_q, candidates, posture, seed)
        if r is None:
            raise RuntimeError(f"{arm}: no {how} grasp of the {kind} where it stands ({plans})")
        flip, use, grasp = extra
        print(f"{arm}: {kind} {how} grasp at {grasp[2] * 100:.1f} cm, wrist roll {math.degrees(r):.0f} deg"
              + (f", {np.linalg.norm(grasp[:2] - centre) * 100:.1f} cm from its centre (moving jaw inside)"
                 if how == "rim" else ""))
        return {"how": how, "roll": r, "flip": flip, "hold_roll": use, "grasp": grasp, "centre": centre,
                "open": level_open if how == "level" else c["rim_open"], "steps": plans}
    finally:
        world.close()


def centre_from_q(q, plan):
    """Arm-frame xy of the centre of the object held with `plan` when the arm is at q: the grasp point (forward
    kinematics) plus the grasp's offset from the centre, turned with the shoulder pan."""
    from planning.kinematics import grasp_pose

    tcp = grasp_pose(q)[0]
    offset = plan["centre"] - plan["grasp"][:2]
    turn = math.atan2(tcp[1], tcp[0]) - math.atan2(plan["grasp"][1], plan["grasp"][0])
    return tcp[:2] + np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]]) @ offset, tcp


def plan_place(arm, start_q, kind, objects, grasp_plan, target_xy, cfg, seed=0):
    """Plan putting the object held with grasp_plan down with its centre at target_xy (TABLE frame): an RRT-Connect
    path (3D, collision-free) from where the arm is to over the spot, with the HELD object attached to the gripper and
    checked against the other object (its footprint, gripper included) and the table; then straight down to the grasp
    height (+ 5 mm) and, after opening, up. The object turns with the shoulder pan, so the grasp point is the target
    plus the grasp's offset from the centre turned by the pan's change. Returns {"steps": [(label, path)]}: over,
    place, up."""
    from planning.planner import plan_sequence

    c = cfg[kind]
    target = to_arm(arm, [*target_xy, 0.0])[:2]
    offset = grasp_plan["grasp"][:2] - grasp_plan["centre"]
    pan0 = math.atan2(grasp_plan["grasp"][1], grasp_plan["grasp"][0])
    point = target + offset
    for _ in range(5):
        turn = math.atan2(point[1], point[0]) - pan0
        point = target + np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]]) @ offset
    z = grasp_plan["grasp"][2] + cfg["release_height"]           # the object's bottom this far over the table
    level = grasp_plan["how"] == "level"
    lift = c["lift"] if level else c.get("rim_lift", c["lift"])
    steps = [("over", [*point, z + lift]), ("place", [*point, z]), ("up", [*point, z + lift])]
    posture = "horizontal" if level else "down"
    # carrying: the other object (with its gripper) kept avoid_margin further off, sideways and above
    world = new_world(arm, start_q, objects, kind, grasp_plan["open"], cfg, margin=cfg["avoid_margin"])
    if level:
        world.level_tolerance_deg = cfg["carry_level_tolerance_deg"]
    q0 = list(start_q)
    q0[ROLL] = grasp_plan["roll"]
    try:
        world.set_start(q0)
        centre, tcp = centre_from_q(q0, grasp_plan)
        bottom = tcp[2] - grasp_plan["grasp"][2]                 # the held object's base, where it is now
        world.hold(q0, [*centre, bottom], objects[kind]["radius"], objects[kind]["top"],
                   [world.other_body] if world.other_body is not None else [])

        def on_reached(label, q):
            if label == "place":                                 # put down: no longer carried
                world.drop_held()

        plans = plan_sequence(world, q0, steps, seed, postures={label: [posture] for label, _ in steps},
                              on_reached=on_reached)
    except RuntimeError as exc:
        raise RuntimeError(f"{arm}: cannot put the {kind} down at {np.round(target_xy, 3)} ({exc})") from exc
    finally:
        world.close()
    return {"steps": plans}


# ---------------------------------------------------------------------------------------------- doing it
def turn_wrist(robot, roll, gripper=None):
    from hardware.arm import follow_path, read_joints_rad

    q = read_joints_rad(robot)
    target = list(q)
    target[ROLL] = roll
    follow_path(robot, [q, target], gripper)


def turning_path(q_now, path, share=0.5):
    """A planned path (planned with the wrist roll already turned) from where the arm is now, the roll turning
    gradually over the first `share` of its points instead of a separate turn on the spot before it."""
    path = [list(q) for q in path]
    n = max(1, int(round(share * (len(path) - 1))))
    r0, r1 = float(q_now[ROLL]), float(path[0][ROLL])
    out = [list(q_now)]
    for i, q in enumerate(path[1:], 1):
        q[ROLL] = r0 + (r1 - r0) * min(1.0, i / n)
        out.append(q)
    if len(out) == 1:
        out.append(path[0])
    return out


def set_gripper(robot, command):
    from hardware.arm import follow_path, read_joints_rad

    q = read_joints_rad(robot)
    follow_path(robot, [q, q], command)


class HoldArm:
    """The robot as the gripper-closing routine sees it: its arm joints read as the LAST COMMANDED positions (not the
    measured ones), so while the gripper closes the arm is held where it was sent, with its sag compensation; the
    measured ones are lower under gravity and holding them let the arm drop as it gripped."""

    def __init__(self, robot):
        self.robot, self.bus = robot, robot.bus
        last = getattr(robot, "last_arm_command", None)
        obs = robot.get_observation()
        self.arm = dict(last) if last else {k: v for k, v in obs.items() if k.endswith(".pos") and k != "gripper.pos"}

    def get_observation(self):
        return {**self.robot.get_observation(), **self.arm}

    def send_action(self, action):
        return self.robot.send_action(action)


def remember_commands(robot):
    """Wrap robot.send_action so robot.last_arm_command holds the last arm joint command (see HoldArm)."""
    send = robot.send_action

    def send_action(action):
        if STOP.is_set() and not getattr(robot, "stopping", False):
            raise Stopped()
        arm = {k: v for k, v in action.items() if k.endswith(".pos") and k != "gripper.pos"}
        if arm:
            robot.last_arm_command = {**(getattr(robot, "last_arm_command", None) or {}), **arm}
        result = send(action)
        hook = getattr(robot, "after_send", None)        # the load recorder (load.py; same thread: bus-safe)
        if hook is not None:
            hook(robot)
        return result

    robot.send_action = send_action
    return robot


def close_on(robot, c):
    """Close the gripper on the object (current or stall = holding). c (cup / bowl settings): empty_below: stopping at
    or below this (0-100) means it closed on nothing (null: off: the bowl's 1 mm wall lets it close almost fully);
    assume_held: true: whatever the gripper reports, it holds (it closed on the thin wall), squeezing on."""
    from hardware.gripper import GRIP_CONFIRM_READINGS, close_gripper_with_current_feedback

    info = {}
    held = HoldArm(robot)
    if c.get("close_to") is not None:                # no feedback: straight to this opening, a short wait, held
        robot.send_action({**held.arm, "gripper.pos": float(c["close_to"])})
        time.sleep(float(c.get("close_wait", 0.3)))
        print(f"{robot.arm_name}: gripper closed to {c['close_to']} (no check)")
        return True, float(c["close_to"])
    grasped, stop, hold, current = close_gripper_with_current_feedback(
        held, 0.0, c["current_ma"], GRIP_CONFIRM_READINGS, c["squeeze"], stall_readings=5,
        empty_below=c.get("empty_below"), close_speed=float(c.get("close_speed", 40.0)), info=info)
    if not grasped and c.get("assume_held"):
        hold = max(stop - c["squeeze"], 0.0)
        robot.send_action({**held.arm, "gripper.pos": hold})
        print(f"{robot.arm_name}: gripper closed to {stop:.1f} ({info.get('reason')}, {current:.0f} mA): a thin wall, "
              "taken as held (assume_held)")
        return True, hold
    print(f"{robot.arm_name}: gripper {'holding' if grasped else 'MISSED'} ({info.get('reason')}, stopped at "
          f"{stop:.1f}, {current:.0f} mA)")
    return grasped, hold


def straight(robot, goal, gripper, speed, **motion):
    """Holding something: a straight line in joint space (between two level poses the gripper's pitch and roll stay
    level all the way), slowly. motion: follow_path's settings for this move (accel, settle_timeout, ...)."""
    from hardware.arm import follow_path, read_joints_rad

    return follow_path(robot, [read_joints_rad(robot), list(goal)], gripper, speed=speed, **motion)


def grasp_check(robot, plan):
    """Where the grasp point is (forward kinematics of the joint READINGS) against where it was planned and aimed,
    printed in cm (arm frame). planned vs aim: the planner; reached vs planned: the motors (sag: they stop short under
    the load); all three right but the real gripper elsewhere: the model / calibration (the joints are not where the
    readings say), fixed with the grasp offsets in config/rice_pour.yaml."""
    from hardware.arm import read_joints_rad
    from planning.kinematics import grasp_pose

    try:
        aim = np.asarray(plan["grasp"], float)
        planned, tilt = grasp_pose(dict(plan["steps"])["grasp"][-1])
        reached, tilt_now = grasp_pose(read_joints_rad(robot))
        f = lambda v: f"x {v[0] * 100:.1f} y {v[1] * 100:+.1f} z {v[2] * 100:.1f}"
        print(f"  {robot.arm_name} grasp check (cm, arm frame): aim {f(aim)} | planned {f(planned)} | reached "
              f"{f(reached)} (tilt {tilt_now:.0f} deg) -> reached is {(reached[2] - aim[2]) * 100:+.1f} cm in height "
              f"from the aim")
    except Exception as error:                  # noqa: BLE001 - a check, never stops the grasp
        print(f"  grasp check failed: {error}")


def do_grasp(robot, plan, c, cfg):
    """Turn the wrist, go in open, close, lift straight up. Returns the gripper hold command, or None on a miss (the
    arm then backs out open)."""
    from hardware.arm import follow_path

    opening = plan["open"]
    steps = dict(plan["steps"])
    turn_wrist(robot, plan["roll"], opening)
    follow_path(robot, plan["steps"][0][1], opening, speed=cfg["move_speed"])
    # the last bit in a straight line (joint space, short, same gripper pitch): straight down onto a rim, straight in
    # to the cup's side; not the planner's path, which can curve
    start = plan["steps"][0][1][-1]
    straight(robot, steps["grasp"][-1], opening, cfg["move_speed"] / 2)
    grasp_check(robot, plan)
    grasped, hold = close_on(robot, c)
    if not grasped:
        straight(robot, start, opening, cfg["move_speed"] / 2)
        return None
    straight(robot, steps["lift"][-1], hold, cfg["carry_speed"] / 2)
    return hold


def do_place(robot, place, opening, hold, cfg):
    """The planned 3D path (around the other object) to over the spot, straight down, open, up (plan_place)."""
    from hardware.arm import follow_path

    steps = dict(place["steps"])
    follow_path(robot, steps["over"], hold, speed=cfg["carry_speed"])
    straight(robot, steps["place"][-1], hold, cfg["carry_speed"] / 2)
    set_gripper(robot, opening)
    follow_path(robot, steps["up"], opening, speed=cfg["move_speed"] / 2, precise=False)


def put_back(robot, plan, c, hold, cfg):
    """From wherever it is: straight back over the grasp point, down, open, out the way it came in."""
    from hardware.arm import follow_path

    opening = plan["open"]
    steps = dict(plan["steps"])
    straight(robot, steps["lift"][-1], hold, cfg["carry_speed"])
    straight(robot, steps["grasp"][-1], hold, cfg["carry_speed"] / 2)
    set_gripper(robot, opening)
    follow_path(robot, list(reversed(steps["grasp"])), opening, speed=cfg["move_speed"] / 2, precise=False)


def start_q(robots, arm):
    """Where `arm` is now (its joint readings, rad): what a plan starts from."""
    from hardware.arm import read_joints_rad

    return read_joints_rad(robots[arm])


def moving_grasp(robots, arm, kind, objects, cfg):
    """How `arm` picks an object up to MOVE it (a drop-off or a regrasp spot): the bowl by its rim from above; the cup
    NEVER from the top: from the side, level, at cup.grasp_height if it can, else the nearest height it can reach
    (cup.move_heights), so it is carried upright and regrasped at grasp_height where it is put down."""
    if kind == "bowl":
        return plan_grasp(arm, start_q(robots, arm), kind, objects, cfg, how="rim", sides=ANY_RIM_SIDES)
    c = cfg["cup"]
    best = c["grasp_height"]
    heights = sorted(c["move_heights"], key=lambda z: abs(z - best))
    try:
        return plan_grasp(arm, start_q(robots, arm), kind, objects, cfg, how="level", heights=heights)
    except RuntimeError as exc:
        reach = np.linalg.norm(to_arm(arm, [*objects["cup"]["xy"], 0.0])[:2])
        if c.get("allow_top_move"):
            print(f"{exc}\n  -> no side grasp at any height ({reach * 100:.0f} cm from {arm}): moving it by its rim "
                  "from above (cup.allow_top_move)")
            return plan_grasp(arm, start_q(robots, arm), kind, objects, cfg, how="rim", sides=ANY_RIM_SIDES)
        raise RuntimeError(f"{arm}: the cup is {reach * 100:.0f} cm from its base: no side grasp at any height there "
                           "(a level gripper needs it about 24 cm or more in front of the arm). Move it further out, "
                           "or set cup.allow_top_move: true to let the arm move it by its rim from above") from exc


def nearest_arm(xy):
    """The follower whose base is nearest a TABLE point: the side of the table it is on."""
    bases = arm_config.bases()
    return min(FOLLOWERS, key=lambda a: math.hypot(xy[0] - bases[a]["x"], xy[1] - bases[a]["y"]))


def redetect(camera, objects, cfg):
    """Look again (the arms out of the way) and update BOTH objects' positions: after a handover / regrasp either may
    have moved or been bumped. One not seen keeps its last position."""
    seen = look(camera, cfg)
    for kind in ("cup", "bowl"):
        if seen.get(kind) is not None:
            moved = float(np.linalg.norm(seen[kind]["xy"] - objects[kind]["xy"]))
            objects[kind]["xy"] = seen[kind]["xy"]
            print(f"  re-detected {kind} at table ({seen[kind]['xy'][0]:+.3f}, {seen[kind]['xy'][1]:+.3f})"
                  + (f", {moved * 100:.1f} cm from where it was thought" if moved > 0.005 else ""))
        else:
            print(f"  {kind} not seen; keeping ({objects[kind]['xy'][0]:+.3f}, {objects[kind]['xy'][1]:+.3f})")


def move_object(robots, camera, objects, cfg, kind, carrier, target, why):
    """`carrier` picks the object up (moving_grasp), carries it level, puts it down at target (TABLE xy), goes
    home; the camera looks again."""
    from hardware.arm import go_home

    print(f"{carrier}: moving the {kind} to ({target[0]:+.3f}, {target[1]:+.3f}): {why}")
    robot, c = robots[carrier], cfg[kind]
    moving = moving_grasp(robots, carrier, kind, objects, cfg)
    hold = do_grasp(robot, moving, c, cfg)
    if hold is None:
        raise RuntimeError(f"{carrier}: missed the {kind} while moving it")
    place = plan_place(carrier, start_q(robots, carrier), kind, objects, moving, target, cfg)
    do_place(robot, place, moving["open"], hold, cfg)
    go_home(robot)
    objects[kind]["xy"] = target
    redetect(camera, objects, cfg)
    print(f"{kind} now at table ({objects[kind]['xy'][0]:+.3f}, {objects[kind]['xy'][1]:+.3f})")


def regrasp_spot(robots, objects, cfg, kind, arm, final):
    """Where in front of `arm` to put the object down to regrasp it: around regrasp_xy, the first spot free of the
    other object where both the put-down (rim grasp from above) and then the final grasp can be planned."""
    moving = moving_grasp(robots, arm, kind, objects, cfg)
    x, y = cfg["regrasp_xy"][arm]
    other = objects["bowl" if kind == "cup" else "cup"]
    need = (footprint(kind, objects, cfg) + footprint("bowl" if kind == "cup" else "cup", objects, cfg)
            + cfg["avoid_margin"] + 0.005)
    here = objects[kind]["xy"]
    for dx in (0.0, -0.03, -0.05, 0.03):
        for fy in (1.0, 0.8, 1.2):
            spot = np.array([x + dx, y * fy])
            if np.linalg.norm(spot - other["xy"]) < need:
                continue
            try:
                plan_place(arm, moving["steps"][-1][1][-1], kind, objects, moving, spot, cfg)
                objects[kind]["xy"] = spot
                final(kind)
                return spot
            except RuntimeError:
                continue
            finally:
                objects[kind]["xy"] = here
    raise RuntimeError(f"{arm}: no spot in front of it where the {kind} can be put down and regrasped")


# ---------------------------------------------------------------------------------------------- the pour
def pour_above(arm, start, cfg):
    """The cup arm's pose pour.above metres straight above its recorded pour start (pose_above)."""
    return pose_above(arm, start, cfg["pour"]["above"])


_POSES_ABOVE = {}            # (arm, start, dz) -> pose: the recorded poses never change in a run: searched once


def pose_above(arm, start, dz):
    """The cup arm's pose pour.above metres straight above its recorded pour start (start: 5 joint angles, rad), the
    gripper turned exactly as it is there (same orientation): M-FRPSO in the planning model. Falls back to start
    (with a note) when no such pose is found. Kept: the same pose is never searched twice (a slow search)."""
    key = (arm, tuple(round(float(v), 5) for v in start), round(float(dz), 5))
    if key not in _POSES_ABOVE:
        _POSES_ABOVE[key] = _search_pose_above(arm, start, dz)
    return list(_POSES_ABOVE[key])


def _search_pose_above(arm, start, dz):
    import pybullet as p

    from planning.sim import World

    world = World([], list(start), gui=False, arm=arm, calibration_path=arm_config.follower_calibration(arm))
    try:
        world.show(start)
        target = world.tcp() + [0.0, 0.0, dz]
        orientation = p.getLinkState(world.robot, world.checker.ee_link_index, computeForwardKinematics=True,
                                     physicsClientId=world.client)[5]
        for seed in range(5):
            result = world.checker.solve(target, target_orientation=orientation, start_q=list(start),
                                         num_particles=160, elite_count=5, max_iterations=160, orientation_weight=0.2,
                                         position_tolerance_m=0.005, orientation_tolerance_rad=math.radians(3.0),
                                         seed=seed)
            if result is not None and result.success:
                return list(result.joint_positions)
    finally:
        world.close()
    print(f"{arm}: no pose {dz * 100:.0f} cm straight above; staying where it is")
    return list(start)


def pour_end_pose(cup, cfg):
    """The pour's tilted pose: the recorded pour start with the wrist at the recorded pour angle (else turned by
    config pour.roll_deg)."""
    end = rad(cup["pour_start"])
    if cup.get("pour_roll_deg") is not None:
        end[ROLL] = math.radians(cup["pour_roll_deg"])
    else:
        end[ROLL] += math.radians(cfg["pour"]["roll_deg"])
    return end


def pour(robot, cup, hold_gripper, cfg, up=None):
    """The pour: from the recorded pour pose (cup option "pour_start"; the arm is there already) only the wrist roll
    turns, to the recorded pour angle (cup option "pour_roll_deg"; without one by config pour.roll_deg): the first
    pour.fast_until_deg quickly, the rest at pour.speed deg/s; waits pour.hold s, rises pour.lift_tilted still at the
    pour angle (to `up`, searched before the round), then turns back upright at pour.back_speed."""
    from hardware.arm import follow_path

    p = cfg["pour"]
    start = rad(cup["pour_start"])
    end = pour_end_pose(cup, cfg)
    stop_sleep(p.get("baseline", 1.0))           # the cup still before it turns (a baseline in the load graph)
    follow_path(robot, [start, end], hold_gripper, speed=p["speed"], accel=p["speed"] * 2)
    print(f"{robot.arm_name}: pouring ({p['hold']:.1f} s)")
    stop_sleep(p["hold"])
    given, up = up, end
    if p.get("lift_tilted"):                     # still at the pour angle: straight up first, then straighten
        up = given if given is not None else pose_above(robot.arm_name, end, p["lift_tilted"])
        quick = p.get("back_speed") or p["speed"]   # the rice is out: up as quickly as the turn back
        follow_path(robot, [end, up], hold_gripper, speed=quick, accel=quick * 2)
    upright = list(up)
    upright[ROLL] = start[ROLL]
    back = p.get("back_speed") or p["speed"]     # the turn back upright: the rice is out, it can be quick
    follow_path(robot, [up, upright], hold_gripper, speed=back, accel=back * 2)


# ---------------------------------------------------------------------------------------------- carrying
def plan_carry(arm, q_from, q_to, kind, grasp_plan, objects, cfg, other_arm=None, other_q=None, columns=()):
    """A collision-checked way for `arm`, holding `kind` (grasp_plan), from q_from to q_to: the held object attached
    to the gripper, the OTHER ARM's model at other_q, columns [(TABLE xy, radius, height[, bottom])] (the other
    object with avoid_margin; with bottom: held up from there) and the table. The straight joint line first (it keeps a level cup level: no spill) when it is free
    all along; else an RRT-Connect path around/over (the wrist's roll fixed on the way, turned at the end). None when
    neither is found (the round then fails: no move is made without a safe path)."""
    from planning.planner import add_column, add_other_arm
    from planning.sim import World

    qf, qt = np.asarray(q_from, float), np.asarray(q_to, float)
    world = World([], list(qf), gui=False, arm=arm, calibration_path=arm_config.follower_calibration(arm),
                  gripper_open=grasp_plan["open"] / 100.0)
    try:
        ids = []
        if other_arm is not None:
            add_other_arm(world, arm_config.arm_from_table(arm), other_arm, other_q)
        for column in columns:                        # (xy, radius, height) from the table, or + bottom (hanging)
            xy, radius, height = column[:3]
            o = to_arm(arm, [*xy, 0.0])
            body = add_column(world, o[0], o[1], radius, height)
            if len(column) > 3:                       # an object held up: from `bottom` to `bottom + height`
                import pybullet as p

                p.resetBasePositionAndOrientation(body, [o[0], o[1], column[3] + height / 2], [0, 0, 0, 1],
                                                  physicsClientId=world.client)
            ids.append(body)
        world.set_start(list(qf))
        centre, tcp = centre_from_q(qf, grasp_plan)
        world.hold(list(qf), [*centre, tcp[2] - grasp_plan["grasp"][2]], objects[kind]["radius"],
                   objects[kind]["top"], ids)
        free = lambda q: world.checker.state_is_collision_free(list(q), check_joint_limits=False)
        steps = max(2, int(np.degrees(np.abs(qt - qf).max()) / 2.0))       # every 2 deg
        if all(free(qf + (qt - qf) * t) for t in np.linspace(0.0, 1.0, steps + 1)):
            return [list(qf), list(qt)]
        goal = qt.copy()
        goal[ROLL] = qf[ROLL]                         # the planning world keeps the wrist roll fixed
        for seed in range(3):
            route = world.find_path(list(goal), seed)
            if route is not None:
                print(f"{arm}: the straight way would hit something: going around/over ({len(route.path)} points)")
                return [list(q) for q in route.path] + [list(qt)]
    except Exception as exc:                          # noqa: BLE001 - planning trouble: the caller decides
        print(f"{arm}: carry planning failed ({exc})")
    finally:
        world.close()
    return None


def held_centre(robot, arm, plan):
    """TABLE xy of the centre of the object `arm` holds now (centre_from_q of its joint readings)."""
    from hardware.arm import read_joints_rad

    centre, _ = centre_from_q(read_joints_rad(robot), plan)
    return (np.linalg.inv(arm_config.arm_from_table(arm)) @ np.array([*centre, 0.0, 1.0]))[:2]


def plan_put_downs(plans, objects, cfg, arms, qs):
    """The put-downs after the pour (config put_down "near"), planned from the poses the arms will be in (qs: arm ->
    5 joint angles): the bowl straight down below where it is, then the cup beside it (below where it is, moved toward
    its own arm in 1 cm steps until the two footprints are clear). Returns {kind: (spot TABLE xy, plan_place plan) or
    None (cannot: it goes back where it was taken from)}. Pure planning: run it while the cup pours."""
    out = {}
    if cfg.get("put_down", "near") != "near":
        return {"bowl": None, "cup": None}
    placed = {k: dict(v) for k, v in objects.items()}
    for kind in ("bowl", "cup"):
        arm = arms[kind]
        centre, _ = centre_from_q(qs[arm], plans[kind])
        spot = (np.linalg.inv(arm_config.arm_from_table(arm)) @ np.array([*centre, 0.0, 1.0]))[:2]
        spots = [spot]
        if kind == "cup":                              # beside the bowl: away from it, in a few directions
            need = footprint("cup", placed, cfg) + footprint("bowl", placed, cfg) + cfg["avoid_margin"]
            away = spot - placed["bowl"]["xy"]
            base = math.atan2(away[1], away[0]) if np.linalg.norm(away) > 1e-6 else 0.0
            spots = [placed["bowl"]["xy"] + need * np.array([math.cos(base + math.radians(d)),
                                                              math.sin(base + math.radians(d))])
                     for d in (0, 30, -30, 60, -60, 90, -90)]
            if np.linalg.norm(spot - placed["bowl"]["xy"]) >= need:
                spots.insert(0, spot)                  # already clear where it is
        out[kind], error = None, None
        for spot in spots:
            others = {k: dict(v) for k, v in placed.items()}
            others[kind]["xy"] = spot
            if kind == "bowl":                         # the cup is still up in the other gripper, not on the table
                others["cup"]["xy"] = None
            try:
                out[kind] = (spot, plan_place(arm, qs[arm], kind, others, plans[kind], spot, cfg))
                placed[kind]["xy"] = spot
                break
            except RuntimeError as exc:
                error = exc
        if out[kind] is None:
            print(f"{error}; it goes back where it was taken from")
    return out


def read_q(robot):
    from hardware.arm import read_joints_rad

    return read_joints_rad(robot)


# ---------------------------------------------------------------------------------------------- setup


def connect_both(cfg):
    """Connect both followers (config/arms.yaml), set the motor settings of config `motors`, send both home."""
    from hardware.arm import MOTION, connect_robot, go_home, on_every_arm

    robots = {arm: remember_commands(connect_robot(arm)) for arm in FOLLOWERS}
    m = cfg["motors"]
    MOTION["sag_max"] = float(m["sag_max_deg"])          # how far past a goal a sagging joint may be pushed
    for name, robot in robots.items():
        for motor, gain in (m.get("p_gain") or {}).items():
            robot.bus.write("P_Coefficient", motor, int(gain))
            print(f"{name}: {motor} P gain {int(gain)}")
    on_every_arm(robots, lambda name, robot: go_home(robot))
    return robots


def shutdown(robots, camera):
    from hardware.arm import on_every_arm, park_and_disconnect

    if robots:
        on_every_arm(robots, lambda name, robot: park_and_disconnect(robot))
    if camera:
        camera.close()
