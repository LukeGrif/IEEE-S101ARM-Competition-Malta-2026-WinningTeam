"""Game 1, pick and place: the live view of every object and bin, Enter, and the arms sort them straight away.

    python run_game.py pick_and_place                          # both arms, working at the same time
    python run_game.py pick_and_place --arm follower_pink      # one arm
    python run_game.py pick_and_place --round shape            # sort by shape (config/games/pick_and_place.yaml)
    python run_game.py pick_and_place --one-at-a-time          # both arms, but one task at a time
    python run_game.py pick_and_place --no-robot               # no arms: detection and planning only
    python run_game.py pick_and_place --headless               # no window: sorts whatever appears, then waits
    python run_game.py pick_and_place --auto                   # the window, but rounds start by themselves
    (or: python -m games.pick_and_place ...)

Built from the shared parts: perception/ (what the camera sees), planning/ (IK and paths), state_machine/ (who does
what, and each arm's behaviour tree), hardware/ (the arms and the gripper), config/ (every setting).

The arms go to their home pose at once (config/arms.yaml home) and the camera window shows, live:
  every object and bin YOLO finds, with its colour and, under it, what will happen to it:
      -> pink                 follower_pink takes it to its bin
      -> pink > drop > blue   follower_pink puts it down in the drop-off area, follower_blue takes it to its bin
      no arm / no red bin     why it will be left
  each arm's reach on the table: its far limit (--max-reach, solid ring) and near limit (--min-reach, thin ring),
  the area both arms reach (light) and, inside it, the drop-off area (brighter): the middle strip between the arms
  where one arm leaves an object for the other. Any free point of it is used, not one fixed point.
Enter: the objects and bins in view now become the round's tasks; each is planned and done at once (no PyBullet
preview, no confirmation, no pauses), both arms at the same time where they do not get in each other's way
(state_machine/coordinator.py: each arm's side and the middle strip are reserved by one arm at a time; each arm takes its
closest object first, skipping ones whose region the other arm holds). Each attempt at an object is a behaviour tree
(state_machine/arm_worker.py task_tree): look where the object and its bin are now (from home, out of the view),
plan, grasp (missed: back off, home, try again from where it is seen next), carry, release, home, and check it is not
seen outside the bin (else try again from there); up to --attempts times. A handed-off object is looked for again by
the arm that takes it over, so one that tipped or slid is picked where it is. When the round is
done its time is printed; Enter again for what is left. h = arms home, t = switch the behaviour-tree window (pink
tree, blue tree, list), f = freeze / unfreeze it, q / Esc = quit (after the moves running now; the arms park at home).

Beside the camera window (which stays as it was), two more live views (monitor/, fed by core/telemetry.py):
  PyBullet window   the table, the arms at their measured joints, every object and bin the camera sees, each arm's
                    planned path (thin, a colour per step), the move it is on (thick), where its gripper really went
                    (dark trail) and a stick figure of the pose the move ends at; over each arm, what it is doing
                    (--no-sim-view: not shown)
  behaviour tree    an arm's whole behaviour tree drawn top-down (its task loop, the attempt with every branch:
                    to a bin or the drop-off, a missed grasp, a missed drop, and what happens after a failed
                    attempt), the path from the root to the node running now in amber, every node grey / amber /
                    green / red (failed, with why); buttons (or t) switch arm or to a list of both arms; a history
                    of every step below (--no-tree-view: not shown)
  grasp numbers     per arm, how its grasps went (outputs/grasp_log.csv, updated after every grasp): held / missed per
                    posture, the planned and reached grasp point's offsets from the object (table, a scatter seen
                    from above, the height errors) and each joint's stop error; g = every grasp / this run only
                    (--no-grasp-view: not shown)
Every step is also appended to outputs/behaviour_log.jsonl (--no-event-log: not), to look back at a mistake.

Which bin each object goes in comes from config/games/pick_and_place.yaml (games/rules.py): colour = the object's colour,
shape = cube -> red, cylinder -> blue, dodecahedron -> green, hexagonal prism -> yellow. Object centres come from the
perception code (perception/live.py, --centre); objects already inside a bin are left out. The gripper opens only as wide as
each object needs (hardware/gripper.py, --grip-margin).

Needs a trained YOLO segmentation model (config/perception.yaml yolo.weights, or --weights) whose classes include the
objects and "bin", and the camera calibration (python 02_calibrate.py camera ...).
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibration.calibrate import arm_from_table, default_arm  # noqa: E402
from games import rules as task_config  # noqa: E402
from hardware.gripper import GRIP_CURRENT_MA, GRIPPER_OPEN  # noqa: E402
from perception.colour import classify, object_pixels, to_hsv  # noqa: E402
from perception.detection import OBJECT_STL_FILES  # noqa: E402

BIN_CLASS = "bin"
WINDOW = "pick and place (Enter = go, h = home, q = quit)"
ARM_BGR = {"follower_pink": (180, 105, 255), "follower_blue": (255, 140, 0)}
BIN_BGR = {"red": (40, 40, 230), "green": (40, 180, 40), "blue": (230, 90, 30), "yellow": (30, 220, 240)}


# ---------------------------------------------------------------------------------------------- perception
def colour_of(frame, polygon, colors):
    """(colour name, confidence) of the pixels inside a detection's outline (perception/colour.py)."""
    poly = np.asarray(polygon, np.int32).reshape(-1, 2)
    h, w = frame.shape[:2]
    x1, y1 = np.clip(poly.min(axis=0), 0, [w - 1, h - 1])
    x2, y2 = np.clip(poly.max(axis=0) + 1, 1, [w, h])
    if x2 - x1 < 3 or y2 - y1 < 3:
        return None, 0.0
    hue, sat = object_pixels(to_hsv(frame), poly, (x1, y1, x2, y2), 0.35, 0.15, 1.01)
    if len(hue) < 20:
        return None, 0.0
    name, confidence, _ = classify(hue, sat, colors)
    return name, confidence


def period_of(name):
    """The angle [deg] after which an object looks the same from above, for its yaw: a bin 360 (its front), a
    pentagonal prism 72 (its faces), the rest 180."""
    from perception.live import PENTAGON_CLASSES

    name = name.casefold()
    return 360.0 if name == BIN_CLASS else 72.0 if name in PENTAGON_CLASSES else 180.0


LYING_CLASSES = ("cube", "cylinder", "hexagonal", "hexagonal_prism")   # the classes that are checked
LYING = None       # shape sorting (the simple game sets it: config/games/pick_and_place_simple.yaml lying): the settings
                   # of perception/lying.py, or None: a "cube" is not checked


def lying_object(vision, item, polygon, cloud, table_from_default):
    """A detection (YOLO's cube, cylinder or prism) that measures like a cylinder or a pentagonal prism LYING on its
    side (perception/lying.py check: a cube is the same on every face, a lying cylinder longer and narrower than a
    lying prism): the item becomes that object
    (name, size), lying: True, with its middle and its height lying (xyz), its long axis' angle (yaw, TABLE deg
    0-180) and its extent (across, along that axis [m]). Else nothing changes. Returns the text to show, or None."""
    from perception import lying
    from perception.silhouette import Camera

    camera_to_table = table_from_default @ np.asarray(vision.camera_to_robot, float)
    cam = getattr(vision, "_table_cam", None)
    if cam is None:
        cam = vision._table_cam = Camera(camera_to_table, vision.cam.K)
    found = lying.check(item["name"], polygon, cam, lying.top_height(cloud, polygon, camera_to_table, LYING), LYING)
    if found is None:
        return None
    item.update(name=found["name"], size=found["size"], lying=True, yaw=float(found["yaw"]),
                extent=tuple(float(v) for v in found["extent"]),
                xyz=np.array([found["xy"][0], found["xy"][1], found["top"]], float))
    other = found.get("other")
    return (f"LYING {found['size']} {found['name']} {100 * found['overlap']:.0f}% (standing "
            f"{100 * found['standing_overlap']:.0f}%" + ("" if other is None else
                                                         f", {other[1]} {other[0]} {100 * other[2]:.0f}%") + ")")


def detect(vision, colors, table_from_default, frame_cloud=None):
    """One live frame -> (canvas, objects, bins). Each is a dict: name, colour, size ("small" / "large", or "" when the
    vision did not measure it), xyz (TABLE frame; an object's top centre, at its size's height), yaw (its angle seen
    from above, TABLE frame, degrees 0-180, or None), pixel, polygon (its mask outline, full-frame pixels). The centres
    are the median over the last frames (perception/live.py --smooth-frames). frame_cloud: a (frame, cloud) already
    grabbed (default: grab one)."""
    frame, cloud = vision.grab() if frame_cloud is None else frame_cloud
    canvas, detections = vision.detect(frame, cloud)
    objects, bins = [], []
    sizes = getattr(vision, "last_sizes", None) or [""] * len(detections)
    yaws = getattr(vision, "last_yaws", None) or {}
    turn = np.degrees(np.arctan2(table_from_default[1, 0], table_from_default[0, 0]))   # vision frame -> TABLE
    for index, ((name, conf, centre, _), polygon, size) in enumerate(zip(detections, vision.last_polygons, sizes)):
        if centre is None:
            continue
        colour, _ = colour_of(frame, polygon, colors)
        xyz = (table_from_default @ np.append(np.asarray(centre, float), 1.0))[:3]
        item = {"name": name.casefold(), "conf": conf, "colour": colour, "xyz": xyz,
                "size": size if size in ("small", "large") else "",   # rect mode puts its rectangle here
                "yaw": None if yaws.get(index) is None else       # deg, TABLE: 0-180 (a bin: 0-360, its low front;
                float((yaws[index] + turn) % period_of(name)),   # a pentagonal prism: 0-72, a face's normal)
                "pixel": np.asarray(polygon).reshape(-1, 2).mean(axis=0), "polygon": np.asarray(polygon).reshape(-1, 2)}
        if (LYING is not None and item["name"] in LYING_CLASSES
                and not getattr(getattr(vision, "args", None), "cubes_only", False)):
            # Game 1 shape sorting can reclassify cylinders or prisms lying on their side.
            try:
                text = lying_object(vision, item, polygon, cloud, table_from_default)
            except Exception as error:                 # noqa: BLE001 - the check never stops the camera
                text = None
                if not getattr(vision, "_lying_error", False):
                    vision._lying_error = True
                    print(f"(the lying-object check failed and is left out: {error})")
            if text is not None and canvas is not None:
                import cv2

                u, v = (int(round(c)) for c in item["pixel"])
                cv2.putText(canvas, text, (u - 60, v + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255), 2)
        if item["name"] == BIN_CLASS:
            bins.append(item)
        elif item["name"] in OBJECT_STL_FILES:
            objects.append(item)
    return canvas, objects, bins


# ---------------------------------------------------------------------------------------------- the view
class TableView:
    """Draws TABLE-frame things on the camera image: each arm's far and near reach rings, the area both arms reach
    and the drop-off area inside it (worked out once: the camera does not move)."""

    def __init__(self, cam, bases, regions, max_reach, min_reach, image_shape, step=0.01):
        self.cam = cam
        self.default_from_table = arm_from_table(default_arm())
        self.rings = []
        angles = np.linspace(0, 2 * np.pi, 181)
        for name, b in bases.items():
            for radius, thickness in ((max_reach, 2), (min_reach, 1)):
                ring = np.column_stack([b[0] + radius * np.cos(angles), b[1] + radius * np.sin(angles),
                                        np.zeros_like(angles)])
                self.rings.append((self.pixels(ring), ARM_BGR.get(name, (200, 200, 200)), thickness))
        gx, gy = np.meshgrid(np.arange(-0.10, 0.80, step), np.arange(-0.70, 0.70, step))
        cells = np.column_stack([gx.ravel(), gy.ravel()])
        within = np.stack([(np.linalg.norm(cells - b, axis=1) >= min_reach) &
                           (np.linalg.norm(cells - b, axis=1) <= max_reach) for b in bases.values()])
        both = within.all(axis=0) if len(bases) > 1 else np.zeros(len(cells), bool)
        drop = both & np.array([regions.of(c) == "middle" for c in cells])
        h, w = image_shape[:2]
        self.shared = self.area(cells[both], step, (h, w))
        self.drop = self.area(cells[drop], step, (h, w))
        self.drop_label = self.pixels(np.append(cells[drop].mean(axis=0), 0.0)[None])[0] if drop.any() else None

    def pixels(self, table_xyz):
        """TABLE-frame points (n x 3) -> image pixels (n x 2, int)."""
        p = np.column_stack([table_xyz, np.ones(len(table_xyz))]) @ self.default_from_table.T
        return np.rint(self.cam.project(p[:, :3])).astype(np.int32)

    def area(self, cells, step, shape):
        mask = np.zeros(shape, np.uint8)
        if len(cells):
            half = step / 2
            corners = np.concatenate([np.column_stack([cells + [dx, dy], np.zeros(len(cells))])
                                      for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half))])
            px = np.ascontiguousarray(self.pixels(corners).reshape(4, -1, 2).transpose(1, 0, 2))
            for quad in px:
                cv2.fillConvexPoly(mask, quad, 1)
        return mask.astype(bool)

    def draw(self, canvas):
        tint = canvas.copy()
        tint[self.shared] = (235, 235, 235)
        tint[self.drop] = (255, 255, 0)
        canvas = cv2.addWeighted(tint, 0.25, canvas, 0.75, 0)
        for px, colour, thickness in self.rings:
            cv2.polylines(canvas, [px], True, colour, thickness)
        if self.drop_label is not None:
            put(canvas, "drop-off area", tuple(self.drop_label - [50, 0]), (255, 255, 0), 0.6)
        return canvas


def put(canvas, text, org, colour, scale=0.55):
    org = (int(org[0]), int(org[1]))
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2)


def add_game_args(ap):
    """The game's options (rules, arms, reach, grasp, bins, planner tuning); shared with the simulator
    (simulation/run.py), so a simulated round plans with exactly the same settings."""
    ap.add_argument("--round", choices=task_config.modes(), default=task_config.default_mode(),
                    help="which bin each object goes in: a mode of config/games/pick_and_place.yaml (default: its 'mode')")
    ap.add_argument("--arm", default="both", help="follower_pink, follower_blue, or both (default)")
    ap.add_argument("--one-at-a-time", action="store_true",
                    help="with both arms: one task at a time (default: both arms work at once where it is safe)")
    ap.add_argument("--no-robot", action="store_true", help="no arms connected: detection and planning only")
    ap.add_argument("--execute", action="store_true", help=argparse.SUPPRESS)     # old flag: Enter now moves the arms
    ap.add_argument("--max-reach", type=float, default=0.45, help="far limit of an arm, from its base [m]")
    ap.add_argument("--min-reach", type=float, default=0.12, help="near limit of an arm, from its base [m]")
    ap.add_argument("--drop-step", type=float, default=0.04, help="spacing of the drop-off area's points [m]")
    ap.add_argument("--attempts", type=int, default=3,
                    help="attempts per object (a missed grasp or a drop outside the bin uses one)")
    ap.add_argument("--redetect-wait", type=float, default=0.6,
                    help="after a miss, use detections from this long after the arm is home [s] (the centres are a "
                         "median over --smooth-frames frames, ~0.5 s at 15 fps)")
    ap.add_argument("--redetect-radius", type=float, default=0.12,
                    help="before each pick, the object is looked for nearest where it was, within this [m]; "
                         "farther only when it is not another task's object")
    ap.add_argument("--redetect-looks", type=int, default=3,
                    help="looks before an object or its bin counts as not seen (the other arm may be in the way)")
    ap.add_argument("--unseen-limit", type=int, default=4,
                    help="attempts that do not find the object or its bin before it is left (not counted as attempts)")
    ap.add_argument("--arrive-tol", type=float, default=5.0,
                    help="a move that times out still counts when every joint is this close to its goal [deg]")
    ap.add_argument("--bin-moved", type=float, default=0.02,
                    help="after the lift the bin is looked at again: moved more than this, the drop is planned "
                         "again [m]")
    ap.add_argument("--approach", type=float, default=0.06, help="height above the object's top to come down from [m]")
    ap.add_argument("--grasp-at", choices=["middle", "top"], default="middle",
                    help="grasp at half the object's height (default), or --grasp-depth below its top")
    ap.add_argument("--level-below-top", type=float, default=0.01,
                    help="a level (horizontal) grasp goes at least this far below the object's top [m]; higher, the "
                         "jaws close over it, so a shorter object is grasped top-down")
    ap.add_argument("--grasp-depth", type=float, default=0.015, help="--grasp-at top: this far below the top [m]")
    ap.add_argument("--min-grasp-z", type=float, default=0.02,
                    help="lowest grasp point for a level grasp [m] (the table clearance check still applies)")
    ap.add_argument("--lift", type=float, default=0.10, help="lift height above the object's top [m]")
    ap.add_argument("--close-radius", type=float, default=0.15,
                    help="--pick-posture auto: closer than this to an arm's base, the gripper picks top-down first [m]")
    ap.add_argument("--pick-posture", choices=["level", "auto"], default="auto",
                    help="auto (default): level first, top-down near the base (--close-radius) or when level has no "
                         "pose; level: the fingers always parallel to the table (never top-down; objects too close to "
                         "the base for that are left)")
    ap.add_argument("--level-tolerance", type=float, default=15.0,
                    help="how far a level gripper may tilt from level [deg] (was 30)")
    ap.add_argument("--ik-stall", type=int, default=30,
                    help="the IK search gives up on a pose after this many iterations without progress (0 = run all "
                         "160); unreachable grasp heights then cost ~0.6 s instead of ~1.5 s")
    ap.add_argument("--level-min-contact", type=float, default=0.015,
                    help="--pick-posture level: a short object may be grasped with the grasp point above its top while "
                         "the fingers cover at least this much of it [m]")
    ap.add_argument("--box-height", type=float, default=None,
                    help="height of the bins [m] (default: the bin's STL, models/objects/bin.stl: 0.08)")
    ap.add_argument("--box-size", type=float, default=None,
                    help="the bins as squares of this side [m] (the old model); default: the bin's STL footprint "
                         "(100 x 132 mm), turned as the camera sees each bin")
    ap.add_argument("--box-margin", type=float, default=0.03, help="the arm keeps this much above a bin's rim [m]")
    ap.add_argument("--drop-above", type=float, default=0.08,
                    help="the jaws at least this high over a bin's rim at release [m]")
    ap.add_argument("--drop-clearance", type=float, default=0.01,
                    help="the held object's bottom this far above the bin as the planner sees it (rim + --box-margin) "
                         "at release [m]: an object grasped high hangs lower, so it is carried higher")
    ap.add_argument("--no-hold-check", dest="hold_check", action="store_false",
                    help="do not check the held object against the bins and the other arm while it is carried")
    ap.add_argument("--no-close-check", dest="close_check", action="store_false",
                    help="do not check the gripper closing at the grasp (the moving jaw's sweep, from the opening "
                         "until it touches the object) against the other objects, the bins and the table")
    ap.add_argument("--drop-inset", type=float, default=0.04,
                    help="the object is released this far inside the bin's rim nearest the arm [m]")
    ap.add_argument("--bin-conf", type=float, default=0.6,
                    help="bins detected with less confidence than this are left out (e.g. a half-visible bin at the "
                         "edge of the view)")
    ap.add_argument("--miss-margin", type=float, default=-1.0,
                    help="-1 (default): the gripper closes until it holds something or is fully closed. >= 0: a grasp "
                         "is also a miss once the gripper closes this many units (0-100) past where the robot model says "
                         "it squeezes the object (faster misses, but the real gripper's scale may not match the model)")
    ap.add_argument("--grip-stall-readings", type=int, default=5,
                    help="holding = the gripper stops moving while closing (this many readings, ~40 ms each, with "
                         "less than 0.5 units of movement) above --grip-empty; 0 = only the current tells")
    ap.add_argument("--grip-close-speed", type=float, default=40.0,
                    help="how fast the gripper closes on an object [units of 0-100 per second; 0 = the servo's full "
                         "speed, as before]: slower is gentler (a block is less likely to be knocked out of the jaws)")
    ap.add_argument("--grip-empty", type=float, default=8.0,
                    help="a gripper that stops at or below this (0-100) has closed on nothing: a miss")
    ap.add_argument("--neighbour-radius", type=float, default=-1.0,
                    help="the other objects as obstacles for the planner. < 0 (default): each object's own size (its "
                         "widest half width, any orientation) + --neighbour-margin; 0: ignored, the gripper may push a "
                         "neighbour (the old default); > 0: a column this many m either side of every object")
    ap.add_argument("--neighbour-margin", type=float, default=0.005,
                    help="room kept around each other object, on top of its size [m]")
    ap.add_argument("--down-roll", choices=["auto", "across"], default="auto",
                    help="top-down grasps: auto (default) turns the wrist so the fingers come down in free space, "
                         "preferring jaws that close along the reach; across: the jaws always close across the reach "
                         "(the old behaviour)")
    ap.add_argument("--down-rolls", type=int, default=3,
                    help="how many wrist rolls a top-down grasp tries, best first")
    ap.add_argument("--finger-clearance", type=float, default=0.006,
                    help="room a finger needs from a neighbour or a bin wall for a wrist roll to count as free [m]")
    ap.add_argument("--clearance", type=float, default=0.005,
                    help="the gripper keeps this far above the table in the plans [m] (was 0.01; a level grasp point "
                         "then goes down to 4.0 cm instead of 4.5 cm; raise it if the fingers touch the table)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--turn-while-moving", action="store_true",
                    help="the wrist turns WHILE the arm moves (to the object, and level over the bin while carrying "
                         "it), not on its own before or after the move; where that is not collision-free it turns on "
                         "its own as before (planning/pick_planner.py, planning/sim.py World.blend_roll)")
    ap.add_argument("--planner", choices=["process", "thread"], default="process",
                    help="process (default): each arm plans in a process of its own, both at the same time and the "
                         "next object ahead while the current one is carried; thread: one plan at a time, in this "
                         "process (the old way)")
    ap.add_argument("--no-prefetch", dest="prefetch", action="store_false",
                    help="do not plan the next object ahead of time (with --planner process)")
    ap.add_argument("--prefetch-tolerance", type=float, default=3.0,
                    help="a plan made ahead is used only when the arm starts within this many degrees (every "
                         "joint) of the home pose it assumed; else the object is planned again")
    ap.add_argument("--grip-current-ma", type=float, default=GRIP_CURRENT_MA)
    ap.add_argument("--grip-margin", type=float, default=0.02,
                    help="the jaws open to the object's width (its STL, widest direction) plus this much [m]")
    ap.add_argument("--grip-open", type=float, default=None,
                    help=f"open the jaws to this fixed command (0-100) instead (the old: {GRIPPER_OPEN:.0f})")
    ap.add_argument("--width", type=int, default=1280, help="window width in pixels")


# ---------------------------------------------------------------------------------------------- main
