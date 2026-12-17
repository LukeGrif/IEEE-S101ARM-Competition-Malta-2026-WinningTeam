"""Game 1, pick and place with the simple behaviour tree (built step by step):

    ↻ round
    ├─ check the table         step 1, state_machine/check_table.py: look until an object and a bin are seen, then
    │                          the lists (only this arm gets near the object and it reaches its bin → its list;
    │                          both arms get near it → both list; neither does it alone →
    │                          handoff list; known objects first, then missed ones, then new ones)
    └─ pick and place          step 2, state_machine/simple_round.py: both arms at once, each ON ITS OWN with its
                               own list, the wrist turning while the arm moves; after a miss, or its list done, an arm
                               goes home and checks the table for its own list only (the other one keeps working)

    python run_game.py pick_and_place_simple                        # the arms and the camera; Ctrl+C stops
    python run_game.py pick_and_place_simple --round shape          # sort by shape (config/games/pick_and_place.yaml)
    python run_game.py pick_and_place_simple --arm follower_pink    # one arm
    python run_game.py pick_and_place_simple --check-only           # step 1 only: the lists, no arm moves
    python run_game.py pick_and_place_simple teach-gripper          # set the gripper opening by hand, saved per arm
    python run_game.py pick_and_place_simple teach-gripper --mm 70  # ... or by the fingertip distance (calibration)
    python run_game.py pick_and_place_simple check-gripper          # real fingertip distance (caliper) -> the twin
    python run_game.py pick_and_place_simple --no-robot             # no arms: one round, planned only
    python run_game.py pick_and_place_simple --scene example --check-only   # a simulator scene instead of the camera
    python 04_simulate.py simple example                            # the whole round in the simulator

The arms first go home (out of the camera's view), then the round runs until Ctrl+C: it keeps looking for new
objects when everything is sorted (the both and handoff lists are not done by anyone yet).
"""
from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import arms as arm_config  # noqa: E402
from games import rules  # noqa: E402
from state_machine.check_table import check_the_table, describe  # noqa: E402


VOTE_RADIUS = 0.025      # [m] detections in different frames this close (TABLE xy) are the same thing
VOTE_SHARE = 0.5         # ... seen in at least this share of the frames: it is there
# a tie between these classes goes to the second: the cube and the (pentagonal) prism look alike from above
TIE_BREAKS = {frozenset(("cube", "hexagonal")): "hexagonal"}


def _winner(votes, ties=None):
    """The value with the most frames ({value: [frame count, summed YOLO confidence]}); a tie: the one `ties` names
    for that pair, else the higher summed confidence."""
    best = max(v[0] for v in votes.values())
    tied = [k for k, v in votes.items() if v[0] == best]
    if len(tied) > 1 and ties:
        chosen = ties.get(frozenset(tied))
        if chosen in tied:
            return chosen
    return max(tied, key=lambda k: votes[k][1])


def vote_frames(frames, radius=VOTE_RADIUS, share=VOTE_SHARE, ties=None):
    """Detections of several frames (a list, oldest first, of each frame's list of dicts with name, size, colour,
    conf, xyz, ...) -> one list: the things seen in at least `share` of the frames (grouped by their TABLE xy within
    `radius`, whatever class each frame gave them), each with its class, size and colour by majority (a tie: `ties`,
    else the higher summed confidence) and the rest (xyz: already the median of its last frames; yaw; pixel;
    polygon) from its latest detection of the winning class and size."""
    import numpy as np

    groups = []                                    # [{"xy": [centres], "items": [(frame index, item)]}]
    for f, items in enumerate(frames):
        taken = set()
        for item in items:
            xy = np.asarray(item["xyz"], float)[:2]
            best, best_d = None, radius
            for g in groups:
                if id(g) in taken:                 # one detection per frame per group
                    continue
                d = float(np.linalg.norm(np.median(g["xy"], axis=0) - xy))
                if d < best_d:
                    best, best_d = g, d
            if best is None:
                best = {"xy": [], "items": []}
                groups.append(best)
            best["xy"].append(xy)
            best["items"].append((f, item))
            taken.add(id(best))
    need = max(1, int(np.ceil(share * len(frames))))
    out = []
    for g in groups:
        if len({f for f, _ in g["items"]}) < need:
            continue
        tally = lambda key: {v: [sum(1 for _, i in g["items"] if i.get(key) == v),
                                 sum(float(i.get("conf") or 0.0) for _, i in g["items"] if i.get(key) == v)]
                             for v in {i.get(key) for _, i in g["items"]}}
        name = _winner(tally("name"), ties)
        mine = [i for _, i in g["items"] if i.get("name") == name]
        size = _winner({k: v for k, v in tally("size").items() if any(i.get("size") == k for i in mine)})
        colour = _winner(tally("colour"))
        base = ([i for i in mine if i.get("size") == size] or mine)[-1]
        item = dict(base)
        item.update(name=name, size=size, colour=colour,
                    conf=float(np.mean([float(i.get("conf") or 0.0) for i in mine])),
                    frames=f"{len(mine)}/{len(frames)}")
        out.append(item)
    return out


class LiveCamera:
    """The ZED with YOLO, grabbed again and again by the main thread (step(): one frame, its drawing for the camera
    window); look() hands the round (another thread) the VOTE of the --smooth-frames frames grabbed after it asked
    (vote_frames: what is there, its class, size and colour by majority over those frames, a cube / prism tie a
    prism), not one frame's detections. Bins: with a colour and at least --bin-conf."""

    def __init__(self, args):
        import numpy as np

        from games.pick_and_place import detect
        from perception.colour import load_colors
        from perception.live import Vision

        self.args, self.detect = args, detect
        self.vision, self.colors = Vision(args), load_colors()
        self.table_from_default = np.linalg.inv(arm_config.arm_from_table(arm_config.default_arm()))
        self.lock = threading.Lock()
        self.grab_lock = threading.Lock()              # the ZED and YOLO (CUDA): one thread at a time, ever
        self.latest = (0.0, [], [])
        self.history = []                              # [(frame number, objects, bins)] the last frames, for look()
        self.frame_no = 0
        self.look_frames = max(1, int(getattr(args, "smooth_frames", 8) or 1))
        # bins seen this close to an arm's base are left out (the arms at home are in the camera's view and may be
        # taken for a bin, which the planner would then put on top of the arm): config bin_keep_out [m]
        self.bases_xy = [np.array([b["x"], b["y"]]) for b in (arm_config.base(a) for a in arm_config.followers())]
        self.bin_keep_out = float(getattr(args, "bin_keep_out", 0.0) or 0.0)
        self.dropped_bins = 0
        self.looping = False                           # set (start_loop) BEFORE the round's thread starts

    def start_loop(self):
        """From now on only the main thread grabs (step); look() waits for its frames."""
        self.looping = True

    def step(self):
        import numpy as np

        with self.grab_lock:
            canvas, objects, bins = self.detect(self.vision, self.colors, self.table_from_default)
        bins = [b for b in bins if b["colour"] and b["conf"] >= self.args.bin_conf]
        if self.bin_keep_out > 0 and bins:
            kept = [b for b in bins if min(np.hypot(*(np.asarray(b["xyz"][:2], float) - xy)) for xy in self.bases_xy)
                    >= self.bin_keep_out]
            if len(bins) - len(kept) != self.dropped_bins:     # said once, when it changes
                self.dropped_bins = len(bins) - len(kept)
                if self.dropped_bins:
                    print(f"camera: {self.dropped_bins} bin(s) within {100 * self.bin_keep_out:.0f} cm of an arm's "
                          f"base left out: " + ", ".join(f"{b['colour']} at ({b['xyz'][0]:.2f}, {b['xyz'][1]:.2f})"
                                                         for b in bins if all(b is not k for k in kept)))
            bins = kept
        with self.lock:
            self.latest = (time.monotonic(), objects, bins)
            self.frame_no += 1                         # numbered, not timed: the clock may not tick between frames
            self.history = (self.history + [(self.frame_no, objects, bins)])[-4 * self.look_frames:]
        return canvas

    def look(self, frames=None, *, require_fresh=False):
        """(objects, bins): the vote of look_frames (--smooth-frames, 8: ~0.5 s at 15 fps) frames grabbed after
        this was asked (vote_frames); after 10 s with fewer, the vote of those there are. frames: that many instead
        (the bin looked at again after the lift: --bin-look-frames, a quick look)."""
        count = max(1, int(frames or self.look_frames))
        with self.lock:
            asked = self.frame_no                      # only frames grabbed after this
        if not self.looping:                           # nobody grabs frames (--check-only): grab them here
            for _ in range(count):
                self.step()
        deadline = time.monotonic() + 10.0
        while True:
            with self.lock:
                fresh = [h for h in self.history if h[0] > asked]
            if len(fresh) >= count or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        fresh = fresh[-count:]
        if require_fresh and len(fresh) < count:
            return None, None
        if not fresh:
            return [], []
        return (vote_frames([h[1] for h in fresh], ties=TIE_BREAKS),
                vote_frames([h[2] for h in fresh]))

    def close(self):
        self.vision.close()


def wait_for_enter(stop):
    """Wait for Enter in the terminal (config/games/pick_and_place_simple.yaml wait_for_enter): everything is loaded
    (the camera, the model, the arms connected, the planners), the table is checked and each arm's first object is
    planned, and NOTHING has moved. The main thread keeps the camera window going meanwhile. True: Enter (or the
    terminal has no input: nothing to wait for); False: stopped instead (q in the window, Ctrl+C)."""
    go = threading.Event()

    def read():
        try:
            input()
        except EOFError:
            pass
        go.set()

    print("\nREADY: the table is checked, the first plans are made, the arms have not moved.\n"
          ">>> Press ENTER here to start: both arms go home, then pick and place at the same time "
          "(q in the camera window or Ctrl+C: do not start) <<<", flush=True)
    threading.Thread(target=read, name="wait for enter", daemon=True).start()
    while not go.wait(0.1):
        if stop.is_set():
            return False
    return not stop.is_set()


def camera_look(args):
    """The camera the round looks with: LiveCamera (the ZED)."""
    return LiveCamera(args)


def table_view(camera, bases, args, image_shape):
    """The arms' regions drawn on the camera image (games/pick_and_place.py TableView): each arm's far reach
    (--max-reach, thick ring) and near limit (--min-reach, thin ring) in its colour, and the area both arms reach
    (light), where the both list's objects are. None without a real camera."""
    if not hasattr(camera, "vision") or not hasattr(camera.vision, "cam"):
        return None
    import cv2
    import numpy as np

    from games.pick_and_place import TableView, put
    from state_machine.coordinator import Regions

    class Regions_(TableView):
        def draw(self, canvas):                        # as the old game, without its drop-off area (no handoffs yet)
            tint = canvas.copy()
            tint[self.shared] = (235, 235, 235)
            canvas = cv2.addWeighted(tint, 0.25, canvas, 0.75, 0)
            for px, colour, thickness in self.rings:
                cv2.polylines(canvas, [px], True, colour, thickness)
            for name, label in self.labels:
                put(canvas, name, tuple(label), self.colour[name], 0.6)
            return canvas

    xy = {a: np.array([b["x"], b["y"]], float) for a, b in bases.items()}
    half = (args.centre_width / 2.0 if getattr(args, "centre_width", None)   # the lists' centre strip
            else arm_config.middle_half_width())
    view = Regions_(camera.vision.cam, xy, Regions(xy, half), args.max_reach,
                    args.min_reach, image_shape)
    from games.pick_and_place import ARM_BGR

    view.colour = {a: ARM_BGR.get(a, (200, 200, 200)) for a in xy}
    reach_mid = 0.6 * args.max_reach                   # each arm's name inside its own region, towards the table
    view.labels = [(a.replace("follower_", ""), view.pixels(np.array([[b[0] + reach_mid, b[1], 0.0]]))[0] - [20, 0])
                   for a, b in xy.items()]
    view.colour.update({a.replace("follower_", ""): c for a, c in view.colour.items()})
    return view


def draw_camera(canvas, labels, marks, arm_state, args, regions=None, clock=None, score=None):
    """The camera window: the arms' regions (table_view), YOLO's drawing, each object's place in the lists of the
    last check (pink 1, blue 2, both, handoff, left; a green ring once placed) and what each arm does."""
    import cv2

    from games.pick_and_place import BIN_BGR, put

    if regions is not None:
        canvas = regions.draw(canvas)

    placed = {id(m["xyz"]) for m in list(marks) if m.get("kind") == "shape" and m.get("state") == "placed"}
    for xyz_id, pixel, text, colour in labels:
        if pixel is None:
            continue
        u, v = (int(c) for c in pixel)
        if xyz_id in placed:
            cv2.circle(canvas, (u, v), 14, (0, 220, 0), 3)
            continue
        put(canvas, text, (u - 30, v + 34), BIN_BGR.get(colour, (255, 255, 255)))
    lines = [f"{args.round} round | q: stop (the arms end their object, go home, park)"]
    top = "   ".join(x.text() for x in (clock, score) if x is not None)
    if top:
        lines.insert(0, top)
    lines += [f"{a.replace('follower_', '')}: {s}" for a, s in sorted(arm_state.items())]
    for i, text in enumerate(lines):
        put(canvas, text, (15, 32 + 28 * i), (0, 255, 0), 0.65)
    width = getattr(args, "width", None)
    if width and canvas.shape[1] > width:
        canvas = cv2.resize(canvas, (width, round(canvas.shape[0] * width / canvas.shape[1])))
    return canvas


def list_labels(bb):
    """{owner: [(id of the object's xyz, pixel, text, bin colour)]} of a checked table, for the camera window: each
    arm's list (after the first check of all; after one arm's check, its own) and, under "shared", both / handoff /
    left."""
    out = {}
    if bb.get("arm") is None:
        for arm, items in bb["lists"].items():
            out[arm] = [(id(it["object"]["xyz"]), it["object"].get("pixel"),
                         f"{arm.replace('follower_', '')} {i + 1}" + (" (missed)" if it.get("missed") else ""),
                         it["bin"]["colour"]) for i, it in enumerate(items)]
    else:
        arm = bb["arm"]
        out[arm] = [(id(t.shape["xyz"]), t.shape.get("pixel"), f"{arm.replace('follower_', '')} {i + 1}",
                     t.box["colour"]) for i, t in enumerate(bb["tasks"])]
    shared = []
    for name in ("both", "handoff"):
        shared += [(id(it["object"]["xyz"]), it["object"].get("pixel"), name, it["bin"]["colour"]) for it in bb[name]]
    shared += [(id(o["xyz"]), o.get("pixel"), "left", None) for o, _ in bb["left"]]
    out["shared"] = shared
    return out


CAMERA_WINDOW = "Game 1 - Camera"                   # the camera window's title
GAME = "pick_and_place_simple"                      # its settings: config/games/pick_and_place_simple.yaml


def small_gripper(arms) -> dict:
    """{arm: {shape name or None: the opening (0-100)}} for small objects: config/games/pick_and_place_simple.yaml
    gripper_small_mm (None: every small object) and gripper_small_mm_by_shape (a shape's own, e.g. hexagonal) as
    fingertip distances, through each arm's gripper calibration (check-gripper); not calibrated (or no setting): not
    in it (the taught opening is used)."""
    from hardware.gripper import command_for_tip_gap

    settings = rules.load(GAME)
    extra = float(settings.get("gripper_extra_mm") or 0.0)       # every object opens this much wider
    wanted = {None: settings.get("gripper_small_mm")}
    wanted.update({str(k): v for k, v in (settings.get("gripper_small_mm_by_shape") or {}).items()})
    out = {}
    for arm in arms:
        for shape, mm in wanted.items():
            if not mm:
                continue
            command = command_for_tip_gap(arm, (float(mm) + extra) / 1000.0)
            if command is not None:
                out.setdefault(arm, {})[shape] = round(command, 1)
    return out


def object_gripper(gripper) -> dict:
    """{arm: the opening (0-100) for the large objects}: the taught one (taught_gripper) opened
    config/games/pick_and_place_simple.yaml gripper_extra_mm wider between the fingertips, through each arm's gripper
    calibration; not calibrated, or no extra: the taught one. (Home and park keep the taught opening.)"""
    from hardware.gripper import command_for_tip_gap, real_tip_gap

    extra = float(rules.load(GAME).get("gripper_extra_mm") or 0.0) / 1000.0
    out = {}
    for arm, taught in gripper.items():
        gap = None if taught is None or not extra else real_tip_gap(arm, taught)
        wider = None if gap is None else command_for_tip_gap(arm, gap + extra)
        out[arm] = taught if wider is None else round(wider, 1)
    return out


def taught_gripper() -> dict:
    """{arm: the gripper opening (0-100) taught by hand, or None} (config/games/pick_and_place_simple.yaml)."""
    return {arm: (None if v is None else float(v)) for arm, v in (rules.load(GAME).get("gripper") or {}).items()}


def teach_gripper(argv=None):
    """Teach each arm's gripper opening by hand: the arm goes home and holds there, only the gripper goes limp (all
    of it with --limp-all: hold the arm!), the terminal shows the gripper's position live; Enter saves it for that
    arm in config/games/pick_and_place_simple.yaml, s + Enter skips the arm. The game then uses it for the opening
    before every grasp, at the release, and at home / park."""
    from core import config
    from hardware.arm import (add_motion_args, apply_motion_args, connect_robot, go_home, park_and_disconnect)
    from hardware.gripper import arm_hold

    ap = argparse.ArgumentParser(prog="run_game.py pick_and_place_simple teach-gripper", description=teach_gripper.__doc__)
    ap.add_argument("--arm", default="both", help="follower_pink, follower_blue, or both (default: one after the other)")
    ap.add_argument("--limp-all", action="store_true", help="the whole arm limp, not only the gripper (hold the arm!)")
    ap.add_argument("--mm", type=float, default=None,
                    help="no hand: the opening at which the fingertips are this many mm apart (from the arm's gripper "
                         "calibration, check-gripper)")
    add_motion_args(ap)
    args = ap.parse_args(argv)
    apply_motion_args(args)
    arms = list(arm_config.followers()) if args.arm == "both" else [args.arm]
    saved = taught_gripper()
    taught = {}
    if args.mm is not None:
        from hardware.gripper import command_for_tip_gap

        for arm in arms:
            command = command_for_tip_gap(arm, args.mm / 1000.0)
            if command is None:
                print(f"{arm}: no gripper calibration yet (run check-gripper and measure): not set")
            else:
                taught[arm] = round(command, 1)
                print(f"{arm}: fingertips {args.mm:.0f} mm apart at {command:.1f} / 100")
        arms = []                                       # no arm moves
    for arm in arms:
        print(f"\n{arm}: connecting ... (now: {saved.get(arm) if saved.get(arm) is not None else 'not taught'})")
        robot = connect_robot(arm)
        try:
            print(f"{arm}: going home")
            go_home(robot)
            if args.limp_all:
                robot.bus.disable_torque()
                print(f"{arm}: torque OFF on the WHOLE arm - hold it")
            else:
                try:
                    robot.bus.disable_torque("gripper")      # only the gripper: the arm keeps its pose
                except TypeError:                            # an older bus: the register itself
                    robot.bus.write("Torque_Enable", "gripper", 0)
                print(f"{arm}: the gripper is limp (the arm holds its pose)")
            print("  Move the jaws by hand to the opening you want. Enter: save it | s + Enter: skip this arm")
            done, answer = threading.Event(), {}

            def wait():
                answer["line"] = input()
                done.set()

            threading.Thread(target=wait, daemon=True).start()
            while not done.is_set():
                position = float(robot.get_observation()["gripper.pos"])
                print(f"\r  {arm}: gripper at {position:5.1f} / 100   ", end="", flush=True)
                done.wait(0.1)
            value = round(float(robot.get_observation()["gripper.pos"]), 1)
            robot.send_action({**arm_hold(robot), "gripper.pos": value})   # hold it there when the torque is back
            robot.bus.enable_torque()
            if answer["line"].strip().lower() in ("s", "skip"):
                print(f"{arm}: skipped (kept {saved.get(arm)})")
            else:
                taught[arm] = value
                print(f"{arm}: {value:.1f} / 100 taught")
        finally:
            park_and_disconnect(robot, gripper=taught.get(arm, saved.get(arm)))
    if taught:
        path = rules.file(GAME)
        data = rules.load(GAME) or {}
        data.setdefault("gripper", {}).update(taught)
        config.save(path, data)
        print("\nSaved in " + str(path) + ": " + ", ".join(f"{a} {v:.1f}" for a, v in taught.items()))
        print("The game now uses it for the opening before each grasp, at the release, and at home / park.")


def gripper_ranges():
    """{arm: (the real gripper's calibrated range [deg], the model's (URDF) gripper joint range [deg])}: both are
    spread over the commands 0-100, so when they differ the model's jaw turns a different angle per command."""
    import math
    import xml.etree.ElementTree as ET

    from core import config
    from core.paths import URDF

    joint = [j for j in ET.parse(URDF).getroot().findall("joint") if j.get("name") == "gripper"][0]
    limit = joint.find("limit")
    model = math.degrees(float(limit.get("upper")) - float(limit.get("lower")))
    out = {}
    for arm in arm_config.followers():
        try:
            motor = config.load(arm_config.calibration_file(arm).parent / "motors.yaml")["gripper"]
            out[arm] = ((motor["range_max"] - motor["range_min"]) * 360.0 / 4096.0, model)
        except Exception:                               # noqa: BLE001 - no calibration copy on this computer
            out[arm] = (None, model)
    return out


def move_gripper(robot, target, timeout=4.0, tolerance=1.0):
    """Move only the gripper to `target` (0-100), the arm held where it is, sending the command again and again
    (LeRobot moves a motor at most a few units per command: one command stopped ~15 units short). Returns where
    the gripper is when it arrived within `tolerance`, stopped moving, or `timeout` ran out."""
    from hardware.gripper import arm_hold

    hold = arm_hold(robot)
    deadline, last, still = time.monotonic() + timeout, None, 0
    position = float(robot.get_observation()["gripper.pos"])
    while time.monotonic() < deadline:
        robot.send_action({**hold, "gripper.pos": float(target)})
        time.sleep(0.05)
        position = float(robot.get_observation()["gripper.pos"])
        if abs(position - target) <= tolerance:
            break
        still = still + 1 if last is not None and abs(position - last) < 0.2 else 0
        if still >= 10:                                  # not moving any more (blocked, or at its limit)
            break
        last = position
    time.sleep(0.3)                                      # let it settle before it is read for the comparison
    return float(robot.get_observation()["gripper.pos"])


def check_gripper(argv=None):
    """How well the digital twin's gripper matches the real one: each real gripper is put at a few openings (its
    taught one first, then --values); you measure the distance between the two FINGERTIPS there with a caliper and
    type it in mm; it is printed next to the model's (what the planner's collision check, the simulator and the live
    twin use) and saved as the arm's gripper calibration (config/calibration/<arm>/gripper.yaml: the models then open
    their jaws to match it) and in outputs/gripper_twin.csv. --model-only: the model's distances, no arm."""
    import csv

    from core.paths import OUTPUTS
    from hardware.gripper import model_gripper_angle, model_tip_gap, save_tip_points

    def model_mm(arm, command, corrected=True):         # the model's fingertip distance at a command [mm]
        return 1000 * model_tip_gap(model_gripper_angle(arm if corrected else None, command))

    ap = argparse.ArgumentParser(prog="run_game.py pick_and_place_simple check-gripper", description=check_gripper.__doc__)
    ap.add_argument("--arm", default="both", help="follower_pink, follower_blue, or both (default)")
    ap.add_argument("--values", type=float, nargs="+", default=[20.0, 40.0, 60.0, 80.0],
                    help="the openings (0-100) to check besides the taught one")
    ap.add_argument("--model-only", action="store_true", help="only the model's gaps (no arm, no measuring)")
    args, rest = ap.parse_known_args(argv)
    arms = list(arm_config.followers()) if args.arm == "both" else [args.arm]
    taught = taught_gripper()
    ranges = gripper_ranges()
    for arm in arms:
        real, model = ranges.get(arm, (None, None))
        if real is not None:
            print(f"{arm}: the real gripper's 0-100 spans {real:.0f} deg, the model's {model:.0f} deg"
                  + ("" if abs(real - model) < 3 else
                     f" ({100 * (real / model - 1):+.0f} % per step: the gaps can only agree at one opening)"))
    if args.model_only:
        values = sorted({*args.values, *(v for v in taught.values() if v is not None)})
        print("\nThe model's fingertip distance (the planner's collision check, the simulator, the live twin):")
        for v in values:
            print(f"  {v:5.1f} / 100: " + "   ".join(f"{a} {model_mm(a, v):5.1f} mm" for a in arms)
                  + f"   (uncorrected model {model_mm(None, v, False):5.1f} mm)"
                  + "".join(f"  <- {a} taught" for a, t in taught.items() if t == v))
        return
    from hardware.arm import add_motion_args, apply_motion_args, connect_robot, go_home, park_and_disconnect
    from hardware.gripper import arm_hold

    mp = argparse.ArgumentParser()
    add_motion_args(mp)
    apply_motion_args(mp.parse_args(rest))
    rows = []
    for arm in arms:
        values = ([taught[arm]] if taught.get(arm) is not None else []) + [v for v in args.values if v != taught.get(arm)]
        print(f"\n{arm}: connecting ...")
        robot = connect_robot(arm)
        try:
            go_home(robot)
            for v in values:
                reached = move_gripper(robot, v)
                model = model_mm(arm, reached)
                label = " (taught)" if v == taught.get(arm) else ""
                if abs(reached - v) > 2.0:
                    print(f"  {arm}: the gripper stopped at {reached:.1f}, not {v:.1f} (blocked, or at its limit): "
                          f"compared there")
                text = input(f"  {arm} at {v:.1f}{label} (reads {reached:.1f}): the model's fingertips {model:.1f} mm "
                             f"apart. Type the distance between the real FINGERTIPS (caliper) in mm, then Enter "
                             f"(Enter alone: skip): ").strip()
                measured = float(text.replace(",", ".")) if text else None
                if measured is not None and measured < 25.0 and reached > 15.0:
                    # the fingertips are never under 25 mm apart at an opening over 15: typed in cm (2026-11-25:
                    # 4.0 for 40 mm went into the table and the model's jaws were 10 times too narrow)
                    print(f"    {measured} looks like cm, not mm: taken as {10 * measured:.0f} mm")
                    measured *= 10.0
                if measured is not None:
                    print(f"    real {measured:.1f} mm, model {model:.1f} mm: the model is "
                          f"{model - measured:+.1f} mm {'wider' if model > measured else 'narrower'}")
                rows.append({"arm": arm, "command": v, "reads": round(reached, 1), "model_mm": round(model, 1),
                             "measured_mm": measured, "error_mm": None if measured is None else round(model - measured, 1),
                             "taught": bool(label)})
        finally:
            park_and_disconnect(robot, gripper=taught.get(arm))
    measured = [r for r in rows if r["measured_mm"] is not None]
    for arm in {r["arm"] for r in measured}:             # the arm's gripper calibration: the models match it now
        save_tip_points(arm, [(r["reads"], r["measured_mm"] / 1000.0) for r in measured if r["arm"] == arm])
        print(f"{arm}: saved as its gripper calibration (config/calibration/{arm}/gripper.yaml)")
    if measured:
        path = OUTPUTS / "gripper_twin.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.is_file()
        with path.open("a", newline="") as handle:
            out = csv.DictWriter(handle, ["time", *rows[0].keys()])
            if new:
                out.writeheader()
            for r in measured:
                out.writerow({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **r})
        print("\n  arm            command  reads   model   real   model - real")
        for r in measured:
            print(f"  {r['arm']:14s} {r['command']:6.1f} {r['reads']:6.1f} {r['model_mm']:6.1f} {r['measured_mm']:6.1f}"
                  f"   {r['error_mm']:+6.1f} mm" + ("   (taught)" if r["taught"] else ""))
        worst = max(measured, key=lambda r: abs(r["error_mm"]))
        print(f"\nWorst: {worst['arm']} at {worst['command']:.1f}: the model {worst['error_mm']:+.1f} mm. "
              f"Saved in {path}")
        print("(model: before this measurement was saved.) A model WIDER than the real jaws plans grasps the real jaws "
              "may not fit around; NARROWER: the collision check misses jaw contacts the real gripper makes. From now "
              "on the models use the measured distance.")


class _Tee:
    """Everything printed goes to the terminal AND to the run's log file (line by line, so a run that is stopped
    or hangs still has its log up to there)."""

    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, text):
        self.stream.write(text)
        try:
            self.file.write(text)
            self.file.flush()
        except (OSError, ValueError):                  # the log is never worth a crash
            pass
        return len(text)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def log_run(name):
    """Keep this run's terminal output in outputs/logs/<name>_<date>_<time>.log as well (returns the file's path).
    The planner's and the arms' lines are all in it; what the ZED SDK and PyBullet print themselves is not."""
    from core.paths import OUTPUTS

    folder = OUTPUTS / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    file = open(path, "w", encoding="utf-8", buffering=1)
    sys.stdout, sys.stderr = _Tee(sys.stdout, file), _Tee(sys.stderr, file)
    return path


def game_args(argv, log_name=None):
    """Use the calibrated Game 1 vision, planning and motor options in another round."""
    from games.pick_and_place import add_game_args
    from hardware.arm import add_motion_args, apply_motion_args
    from perception.live import add_vision_args

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.set_defaults(scene=None)                        # (the development branch's simulator scenes: not here)
    ap.add_argument("--check-only", action="store_true", help="step 1 only: check the table, print the lists")
    ap.add_argument("--look-wait", type=float, default=0.5, help="between two looks when nothing is found [s]")
    ap.add_argument("--headless", action="store_true", help="no windows (the camera and the tree view)")
    ap.add_argument("--no-tree-view", action="store_true", help="no window of the tree's big blocks")
    ap.add_argument("--round-time", type=float, default=None,
                    help="the whole round's time [s] (default: config/games/pick_and_place_simple.yaml round_time; "
                         "0: no limit): then no new object, the one held is placed, the arms go home")
    ap.add_argument("--grasp-tolerance", type=float, default=0.006,
                    help="the planned grasp point may be at most this far from the object [m] (else no plan: the "
                         "object is left for a later check); the other games allow 0.012")
    ap.add_argument("--shared-margin", type=float, default=0.02,
                    help="an arm's list only has objects the other arm does not reach even this far past --max-reach; "
                         "the area both arms reach (one arm at a time in it) is --max-reach plus this [m]")
    ap.add_argument("--path", choices=["direct", "rrt"], default=None,
                    help="direct: straight moves, over the top when blocked (no RRT-Connect); rrt: as before "
                         "(default: config/games/pick_and_place_simple.yaml path)")
    add_game_args(ap)                                  # --arm, --round, --max-reach, --no-robot, the planner's options
    from hardware.gripper import GRIP_CURRENT_MA

    # holding is confirmed at config/games/pick_and_place_simple.yaml grip_current_ma (115 mA; the other games: 80):
    # the jaws squeeze harder before the grip counts, so a light touch on an edge is not taken for a hold;
    # --grip-current-ma overrides it
    ap.set_defaults(grip_current_ma=float(rules.load(GAME).get("grip_current_ma") or round(1.2 * GRIP_CURRENT_MA, 1)))
    # the gripper closes at config/games/pick_and_place_simple.yaml close_speed (25 units/s; --grip-close-speed)
    ap.set_defaults(grip_close_speed=float(rules.load(GAME).get("close_speed", 40.0)))
    add_vision_args(ap)                                # the camera's options (perception/live.py)
    add_motion_args(ap)
    # the arms' speed from config/games/pick_and_place_simple.yaml (speed, accel, return_speed, return_accel), when
    # set there; --speed / --accel / --return-speed / --return-accel on the command line still override them
    ap.set_defaults(**{key: float(value) for key, value in rules.load(GAME).items()
                       if key in ("speed", "accel", "return_speed", "return_accel") and value is not None})
    args = ap.parse_args(argv)
    apply_motion_args(args)
    args.gui = False
    if not args.no_robot:                              # a real run: its log is kept
        print(f"This run's log: {log_run(log_name or args.round)}")
    args.turn_while_moving = True                      # the wrist turns while the arm moves (pick and place)
    args.plan_ahead_from_release = True              # the next object planned while one is carried, from the bin
    settings = rules.load("pick_and_place_simple")    # config/games/pick_and_place_simple.yaml
    args.squeeze_extra = float(settings.get("squeeze_extra", 0.0))
    args.grip_confirm_readings = int(settings.get("confirm_readings", 3))
    args.misses_before_last = int(settings.get("misses_before_last", 1))
    args.plan_timeout = float(settings.get("plan_timeout") or 0.0) or None   # give up on a slow plan [s]
    args.centre_width = float(settings.get("centre_width") or 0.0) or None   # the centre strip [m]
    args.bin_keep_out = float(settings.get("bin_keep_out") or 0.0)   # bins this close to an arm's base: ignored [m]
    args.fixed_finger_clearance = settings.get("fixed_finger_clearance")   # the grasp point off the fixed finger
    # objects standing close together (planning/footprints.py, planning/pick_planner.py, state_machine/check_table.py)
    args.neighbour_shape = settings.get("neighbour_shape") or "column"   # footprint: the other objects' real outline
    if settings.get("neighbour_margin") is not None and args.neighbour_margin == 0.005:   # not on the command line
        args.neighbour_margin = float(settings["neighbour_margin"])
    args.contact_depths = [float(d) for d in settings.get("contact_depths") or []]   # the fingers may push a neighbour
    args.room_first = float(settings.get("room_first") or 0.0) or None   # an arm's list from a pile's outside in
    args.drop_centre_first = True                    # released over the bin's centre, or where the arm reaches in it
    args.drop_edge = float(settings.get("drop_edge", 0.025))   # ... at least this far inside its walls [m]
    args.drop_reach = settings.get("drop_reach")     # ... within this of the arm's base [m] (null: --max-reach)
    args.drop_edge_min = settings.get("drop_edge_min")   # ... or nearer its walls, where the arm reaches no deeper
    args.drop_pivot_reach = settings.get("drop_pivot_reach")   # the reach over a bin, from the shoulder pan axis [m]
    if settings.get("drop_above") is not None and args.drop_above == 0.08:   # not given on the command line
        args.drop_above = float(settings["drop_above"])
    if settings.get("drop_clearance") is not None and args.drop_clearance == 0.01:
        args.drop_clearance = float(settings["drop_clearance"])
    if settings.get("approach") is not None and args.approach == 0.06:     # not given on the command line
        args.approach = float(settings["approach"])
    args.ik = settings.get("ik", "analytic")          # numeric: DLS, then M-FRPSO (planning/ik.py)
    args.path = args.path or settings.get("path", "rrt")   # direct: straight moves, over the top when blocked; no RRT
    args.travel_height = settings.get("travel_height")  # path direct: the height it goes over the top at [m]
    args.shared_work = dict(settings.get("shared_work") or {})   # after its own list: both + handoff lists
    # shape sorting: a "cube" that measures like a cylinder or a pentagonal prism lying on its side is that object
    from games import pick_and_place as detection

    lying = dict(settings.get("lying") or {})
    detection.LYING = ({k: v for k, v in lying.items() if k != "rounds"}
                       if args.round in (lying.get("rounds") or []) else None)
    if detection.LYING is not None:
        print("Shape sorting: every \"cube\" is measured; a cylinder or a pentagonal prism lying on its side is "
              "sorted as what it is (perception/lying.py)")
    args.sweep = dict(settings.get("sweep") or {})    # plans failing in a row: the closed gripper through the pile
    if args.sweep.get("enabled"):                     # the taped area (the tape step): nothing is pushed to its edge
        from core import config
        from core.paths import CAMERA_CALIBRATION_FILE

        args.sweep["tape"] = (config.load(CAMERA_CALIBRATION_FILE, {}, required=False) or {}).get("tape")
    args.relook = args.round in (settings.get("relook") or [])   # look again before a grasp and a drop
    # look at the bin again after every lift (moved: the drop planned again where it is now); relook includes it
    args.bin_relook = args.relook or args.round in (settings.get("bin_relook") or [])
    # after the lift: home with the object held, and the bin looked for from there (out of the camera's view)
    args.home_before_drop = args.round in (settings.get("home_before_drop") or [])
    if args.round_time is None:                       # the whole round [s]: then the arms finish and go home
        args.round_time = float(settings.get("round_time") or 0.0) or None
    args.wait_for_enter = bool(settings.get("wait_for_enter", False))   # loaded, then Enter before any move
    args.side_roll_outward = True                    # side picks: the moving finger on the arm's outer side
    args.no_robot = args.no_robot or bool(args.scene)

    return args


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["teach-gripper"]:
        return teach_gripper(argv[1:])
    if argv[:1] == ["check-gripper"]:
        return check_gripper(argv[1:])
    args = game_args(argv)
    settings = rules.load(GAME)

    from hardware import gripper as jaw
    from planning.pick_planner import object_stl
    from state_machine.coordinator import bins_from_args

    bins_from_args(args)                               # where an arm drops into a bin (coordinator.bin_drop)
    bases = arm_config.bases()
    if args.arm != "both":
        if args.arm not in bases:
            raise SystemExit(f"unknown arm {args.arm!r}; known: {', '.join(bases)} or both")
        bases = {args.arm: bases[args.arm]}
    bin_colour = lambda obj: rules.bin_colour(obj["name"], obj["colour"], args.round)
    gripper = {arm: v for arm, v in taught_gripper().items() if arm in bases}
    if any(v is not None for v in gripper.values()):
        print("Gripper taught by hand (config/games/pick_and_place_simple.yaml): "
              + ", ".join(f"{a} {v:.1f}" for a, v in gripper.items() if v is not None))
    gripper_small = small_gripper(bases)
    gripper_objects = object_gripper(gripper)          # the large objects: the taught opening + gripper_extra_mm
    if gripper_objects != gripper:
        print(f"Every object opens {rules.load(GAME).get('gripper_extra_mm')} mm wider (gripper_extra_mm); the large "
              "ones: " + ", ".join(f"{a} {v:.1f}" for a, v in gripper_objects.items() if v is not None))
    if gripper_small:
        mm = {None: rules.load(GAME).get("gripper_small_mm"), **(rules.load(GAME).get("gripper_small_mm_by_shape") or {})}
        for shape in sorted({s for v in gripper_small.values() for s in v}, key=str):
            print(f"Small {shape or 'objects'}: the gripper opens to {mm.get(shape)} mm: "
                  + ", ".join(f"{a} {v[shape]:.1f}" for a, v in gripper_small.items() if shape in v))
    print(f"Sorting {rules.describe(args.round)}; arms: {', '.join(bases)}")
    stop = threading.Event()
    camera = camera_look(args)

    if args.check_only:                                # step 1 only: nothing moves
        try:
            bb = check_the_table(camera.look, bases, args.max_reach, bin_colour, stop, args.look_wait,
                                 margin=args.shared_margin, centre_width=args.centre_width,
                                 room_first=args.room_first)
            if bb["ok"]:
                print(describe(bb))
        except KeyboardInterrupt:
            stop.set()
        finally:
            camera.close()
        return

    from hardware.arm import connect_robot, go_home, on_every_arm, park_and_disconnect, read_joints_rad, send_joints
    from planning.pick_planner import HOME_Q
    from planning.planner_service import ArmPlanner
    from state_machine.arm_worker import TaskActions
    from state_machine.simple_round import Board, RoundClock, RoundScore, play

    def opening(o):
        if args.grip_open is not None:
            return args.grip_open
        return jaw.open_command(jaw.object_width(object_stl(o)), args.grip_margin)   # as wide as its size needs

    robots, planners, tree_view = {}, {}, None
    windows = not args.headless and not args.scene
    state = {"moved": False}                           # an arm has moved: parked at the end (else only disconnected)
    try:
        for name in bases:
            robots[name] = None if args.no_robot else connect_robot(name)
        planners = {n: ArmPlanner(n, args, args.planner, HOME_Q) for n in bases}
        getattr(camera, "start_loop", lambda: None)()  # from here on only this thread grabs frames

        def all_home():
            if args.no_robot:
                return
            state["moved"] = True
            print("Arms going home (out of the camera's view) ...")
            on_every_arm(robots, lambda name, robot: go_home(robot, **(
                {} if gripper.get(name) is None else {"gripper": gripper[name]})))   # hardware/arm.py go_home

        gated = args.wait_for_enter
        if gated and not args.no_robot:
            # the table is checked and the first plans are made from where the arms stand NOW, taken for the home
            # pose: an arm elsewhere is in the camera's view, and its first plan is made again once it is home
            for name, robot in robots.items():
                off = math.degrees(max(abs(a - b) for a, b in zip(read_joints_rad(robot), HOME_Q)))
                if off > args.prefetch_tolerance:
                    print(f"NOTE: {name} is {off:.0f} deg from its home pose: it may hide objects from the camera, "
                          f"and its first plan is made again after the start. Park the arms at home before running")
        elif not gated:
            all_home()

        def before_start():                            # in the round's thread: the first plans are ready
            if not wait_for_enter(stop):
                return False
            all_home()
            return True
        marks, board, last_q = [], Board(), {n: list(HOME_Q) for n in bases}
        actions = {n: TaskActions(n, robots[n], board, marks, last_q, args, (send_joints, read_joints_rad), [], None,
                                  planners[n]) for n in bases}
        for n, w in actions.items():
            w.home_gripper = gripper.get(n)                # home with the taught opening (None: as before)
        if windows and not args.no_tree_view:
            from monitor.simple_tree_view import SimpleTreeView

            tree_view = SimpleTreeView(list(bases))
        labels, result = {}, {}
        on_check = lambda bb: labels.update(list_labels(bb))      # one arm's check: only its labels change

        def round_():
            try:
                result.update(play(camera.look, bases, args, actions, marks, bin_colour, opening, stop,
                                   watch=not args.no_robot, rounds=1 if args.no_robot else None, on_check=on_check,
                                   gripper=gripper_objects, clock=clock, score=score,
                                   gripper_small=gripper_small,
                                   before_start=before_start if gated else None))
            except Exception:                          # noqa: BLE001 - reported; the main thread parks the arms
                import traceback

                traceback.print_exc()
                stop.set()

        clock = RoundClock(args.round_time)            # the round's clock (time up: stop)
        score = RoundScore(lambda shape: rules.points(shape["name"], shape.get("size")))   # the rules' points
        regions = None                                 # the arms' regions on the image (made at the first frame)
        worker = threading.Thread(target=round_, name="round", daemon=True)
        worker.start()
        if windows:
            import cv2

            # a window that can be resized with the mouse (the picture keeps its shape), opened at
            # config/games/pick_and_place_simple.yaml window_width (null: the picture's own size)
            cv2.namedWindow(CAMERA_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            window_sized = not settings.get("window_width")
            print("Windows: the camera (YOLO) and the tree's big blocks; q in a window stops; drag the camera "
                  "window's edge to resize it")
        try:
            while worker.is_alive():                   # the main thread: the camera and the windows
                canvas = camera.step()
                if not windows:
                    if canvas is None:
                        worker.join(0.2)
                    continue
                if canvas is not None:
                    if regions is None:
                        regions = table_view(camera, bases, args, canvas.shape) or False
                    if not window_sized:               # once, from the first picture's shape
                        window_sized = True
                        wide = int(settings["window_width"])
                        cv2.resizeWindow(CAMERA_WINDOW, wide,
                                         int(round(wide * canvas.shape[0] / canvas.shape[1])))
                    cv2.imshow(CAMERA_WINDOW, draw_camera(canvas, [x for v in list(labels.values())
                                                                               for x in v], marks,
                                                                      board.arm_state, args, regions or None,
                                                                      clock, score))
                if tree_view is not None:
                    tree_view.show()
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27) and not stop.is_set():
                    print("\nq: stopping after the moves running now ...")
                    stop.set()
        except KeyboardInterrupt:
            stop.set()
            print("\nStopping after the moves running now ...")
        while worker.is_alive():                       # the arms end their object and go home
            try:
                worker.join(0.2)
            except KeyboardInterrupt:
                pass
        if result:
            print(f"Score as the tree counted it (objects released over their bin): {score.text()}")
            print(f"\n{result['checks']} check(s) of the table: {result['placed']} placed, {result['missed']} missed"
                  + (f"; stopped: {', '.join(result['stopped'])}" if result["stopped"] else ""))
    except KeyboardInterrupt:
        stop.set()
        print("\nStopping ...")
    finally:
        for step in (camera.close, *[p.close for p in planners.values()],
                     lambda: tree_view is not None and tree_view.close(),
                     lambda: windows and __import__("cv2").destroyAllWindows()):
            try:
                step()
            except Exception as error:                  # noqa: BLE001 - the arms still park
                print(f"(while stopping: {error})")
        connected = {n: r for n, r in robots.items() if r is not None}
        if connected:                                  # stopped before Enter: nothing moved, nothing moves now
            on_every_arm(connected, lambda name, robot: park_and_disconnect(
                robot, park=None if state["moved"] else False, gripper=gripper.get(name)))
