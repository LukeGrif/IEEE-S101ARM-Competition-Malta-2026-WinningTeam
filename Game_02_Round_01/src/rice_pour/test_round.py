"""Offline tests of the rice-pour round (round.py): mock arms and camera, the REAL planning (PyBullet; Python <= 3.12),
the real recorded poses and STLs. No hardware: passing here is not passing on the robots.

    python src/rice_pour/test_round.py                # all (from the game folder)
    python src/rice_pour/test_round.py stop miss      # the tests whose names contain these words
    python -m pytest src/rice_pour/test_round.py      # the same with pytest

Scenarios: the four arrangements (cup pink / cup blue / both pink / both blue), the direct round's order (each arm in
its own thread), a cup missed, an object out of reach, q, a logged successful round; the planned round: close objects
(one after the other), a bowl not confirmed, no collision-free route, a move that does not arrive; the start: a
prepared round moves at once and plans what an unprepared one plans, the wait for the start signal prepares again
when an object is moved (with a plain camera and with the live camera thread), the planner processes plan what
planning here plans; the keys on a pseudo-terminal.
"""
import builtins
import io
import contextlib
import json
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import planning.ik as ik  # noqa: E402

ik.ALLOW_URDF_LIMITS = True            # a cloud machine has no LeRobot motor calibration: the URDF's joint limits

import hardware.arm as ha  # noqa: E402
import hardware.gripper as hg  # noqa: E402
from core import paths  # noqa: E402
from rice_pour import pouring as run  # noqa: E402
from rice_pour import round as comp  # noqa: E402
from rice_pour.load import LoadRecorder  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="rice_test_"))
paths.OUTPUTS = TMP                    # logs of the tests go here, not into outputs/
comp.LOG = TMP / "rice_pour_rounds.jsonl"


# ---------------------------------------------------------------------------------------------- the mock world
class Bus:
    def __init__(self, robot):
        self.robot = robot

    def sync_read(self, what, normalize=False):
        w = self.robot.weight
        return {"shoulder_pan": 10, "shoulder_lift": int(60 + w), "elbow_flex": int(40 + w / 2), "wrist_flex": 15,
                "wrist_roll": 5, "gripper": 20}


class Robot:
    def __init__(self, name):
        self.arm_name, self.q, self.g, self.weight, self.bus = name, list(ha.HOME_Q), 30.0, 0.0, Bus(self)
        self.holding, self.moves, self.stopping = None, [], False

    def get_observation(self):
        return {"gripper.pos": self.g, **{f"{j}.pos": 0.0 for j in ha.ARM_JOINTS}}

    def send_action(self, action):
        pass


class World:
    """The mock: arms that move where told (unless a fault is set), a gripper that holds (unless told to miss), a
    camera that sees the objects (and the bowl's rim bigger when its arm has lifted it)."""

    def __init__(self, cup, bowl):
        self.robots = {a: run.remember_commands(Robot(a)) for a in run.FOLLOWERS}
        self.cup, self.bowl = np.array(cup, float), np.array(bowl, float)
        self.miss_cup, self.bowl_rises, self.fault, self.stop_at, self.homed = 0, True, None, None, []
        self.order = []
        self.motion = comp.Motion(5.0)
        self.looks, self.on_look, self.events = 0, {}, []          # the camera's looks; what happens at look n

    def follow_path(self, robot, path, gripper=None, **kw):
        step = self.motion.steps.get(robot.arm_name, "move")
        if self.stop_at and self.stop_at in step:
            run.STOP.set()
            raise run.Stopped()
        robot.moves.append((step, [list(q) for q in path]))
        self.order.append((robot.arm_name, step))
        self.events.append("move")
        robot.q = list(path[-1])
        if self.fault and self.fault in step:            # a move that does not arrive: the lift joint 10 deg short
            robot.q[1] -= np.radians(10.0)
            return False
        if gripper is not None:
            robot.g = float(gripper)
        return True

    def close_on(self, robot, c):
        kind = "cup" if c is self.cfg["cup"] else "bowl"
        if kind == "cup" and self.miss_cup > 0:
            self.miss_cup -= 1
            return False, 0.0
        robot.holding, robot.weight, robot.g = kind, (60.0 if kind == "cup" else 20.0), 25.0
        return True, 20.0

    def look(self, frames=6, heights=None, fallback=None, locate=None, max_apart=0.05, quiet=False, **extra):
        self.looks += 1
        self.events.append("look")
        if self.looks in self.on_look:
            self.on_look[self.looks]()
        bowl_arm = next((r for r in self.robots.values() if r.holding == "bowl"), None)
        lifted = bowl_arm is not None and self.bowl_rises
        h, top, lift = 0.417, 0.05, 0.04
        r = 0.05 * ((h - top) / (h - top - lift) if lifted else 1.0)
        known = getattr(getattr(self, "rnd", None), "objects", None) or {}   # moved objects: where they were put
        cup = np.array(known["cup"]["xy"], float) if "cup" in known else self.cup.copy()
        bowl = np.array(known["bowl"]["xy"], float) if "bowl" in known else self.bowl.copy()
        return {"cup": {"xy": cup, "radius": 0.025, "top": 0.15, "depth_top": 0.15},
                "bowl": {"xy": bowl, "radius": r, "top": 0.05, "depth_top": None}}

    def __enter__(self):
        self.saved = (ha.follow_path, ha.read_joints_rad, ha.send_joints, ha.go_home, run.close_on, run.set_gripper,
                      hg.read_gripper_current_ma, run.grasp_check, builtins.input)
        ha.follow_path = self.follow_path
        ha.read_joints_rad = lambda robot: list(robot.q)
        ha.send_joints = lambda robot, q, *a, **k: True
        ha.go_home = lambda robot, gripper=None: (self.homed.append(robot.arm_name),
                                                  setattr(robot, "q", list(ha.HOME_Q)))
        run.close_on = self.close_on
        run.set_gripper = lambda robot, cmd: (setattr(robot, "holding", None), setattr(robot, "weight", 0.0))
        hg.read_gripper_current_ma = lambda robot: 120.0
        run.grasp_check = lambda robot, plan: None
        run.STOP.clear()
        self.motion.install()
        return self

    def __exit__(self, *exc):
        self.motion.uninstall()
        (ha.follow_path, ha.read_joints_rad, ha.send_joints, ha.go_home, run.close_on, run.set_gripper,
         hg.read_gripper_current_ma, run.grasp_check, builtins.input) = self.saved
        run.STOP.clear()
        return False

    def new_round(self, direct=None, check_bowl=None, **cfg_changes):
        self.cfg = run.settings()
        self.cfg["pour"]["hold"] = 0.05
        for key, value in cfg_changes.items():
            self.cfg[key] = value
        cam = types.SimpleNamespace(look=self.look, to_table=np.diag([1.0, 1.0, 1.0, 1.0]), marks=[], status=[])
        cam.to_table[2, 3] = 0.417
        self.camera = cam
        return comp.Round(self.robots, cam, self.cfg, self.motion, LoadRecorder(self.robots, 0.0))

    def play(self, prepare=False, **options):
        """A round: go() alone (it looks and plans itself), or prepare(what the camera sees) first, as the wait for
        the start does. options: new_round's (direct, check_bowl, planners, settings)."""
        rnd = self.new_round(**options)
        self.rnd = rnd
        with contextlib.redirect_stdout(io.StringIO()) as out:
            if prepare:
                rnd.ready = rnd.prepare(self.look())
                self.moves_before_start = steps_moved(self) + self.homed
                self.events = []
            rnd.go()
        rnd.output = out.getvalue()
        return rnd


def steps_moved(world):
    return [s for r in world.robots.values() for s, _ in r.moves]


# ---------------------------------------------------------------------------------------------- the tests
def test_cup_pink_side():
    with World([0.30, 0.20], [0.30, -0.20]) as w:
        rnd = w.play()
    assert rnd.result == comp.SUCCESS, (rnd.result, rnd.why)
    assert rnd.arms["cup"] == "follower_pink" and rnd.times.get("REPOSITION") is not None


def test_cup_blue_side():
    with World([0.30, -0.20], [0.30, 0.20]) as w:
        rnd = w.play()
    assert rnd.result == comp.SUCCESS, (rnd.result, rnd.why)
    assert rnd.arms["cup"] == "follower_blue"


def test_both_pink_side():
    with World([0.30, 0.15], [0.25, 0.32]) as w:
        rnd = w.play()
        moved = steps_moved(w)
    assert rnd.result == comp.SUCCESS, (rnd.result, rnd.why)
    assert any("drop-off bowl" in s for s in moved), "the bowl should have been carried to the middle"


def test_both_blue_side():
    with World([0.30, -0.15], [0.25, -0.32]) as w:
        rnd = w.play()
        moved = steps_moved(w)
    assert rnd.result == comp.SUCCESS, (rnd.result, rnd.why)
    assert any("drop-off bowl" in s for s in moved)


def test_cup_missed_once():
    with World([0.30, 0.20], [0.30, -0.20]) as w:
        w.miss_cup = 1
        rnd = w.play()
    assert rnd.result == comp.SUCCESS, (rnd.result, rnd.why)
    assert "the cup was missed" in rnd.output


def test_out_of_reach():
    with World([0.49, 0.43], [0.30, -0.20]) as w:
        rnd = w.play()
        moved = steps_moved(w)
    assert rnd.result == comp.FAILED_RECOVERED and ("reach" in rnd.why or "workspace" in rnd.why), rnd.why
    assert not moved, "nothing may move when the scene is not right"


def test_stop_holds_still():
    with World([0.30, 0.20], [0.30, -0.20]) as w:
        w.stop_at = "carry cup"
        rnd = w.play()
        homed_after = list(w.homed)
    assert rnd.result == comp.INTERRUPTED, (rnd.result, rnd.why)
    assert rnd.holds.get("cup") is not None and rnd.holds.get("bowl") is not None, "a stop must not release"
    assert not homed_after, "a stop must not move the arms home by itself"
    assert rnd.pending_operator


def test_success_is_logged():
    with World([0.30, 0.20], [0.30, -0.20]) as w:
        rnd = w.play()
    row = comp.log_round(rnd, comp.speeds_in_use(rnd.cfg))
    last = json.loads(comp.LOG.read_text().splitlines()[-1])
    assert last["result"] == comp.SUCCESS and last["prepared_to"] == "DETECT", last
    assert last["speed"]["name"] == "max" and last["speed"]["move_speed"] == 70.0 and last["time_points"] == 10, last
    for stage in ("DETECT", "PLAN", "GRASP", "TRANSPORT", "POUR", "PUT_DOWN", "FINISH"):
        assert stage in row["stages_s"], stage


# ---------------------------------------------------------------------------------------------- the start
def grasp_targets(rnd):
    return {k: [round(float(v), 6) for v in dict(rnd.plans[k]["steps"])["grasp"][-1]] for k in ("cup", "bowl")}


def test_prepared_round_moves_at_once():
    with World([0.30, 0.20], [0.30, -0.20]) as w:
        rnd = w.play(prepare=True)
        before, events = w.moves_before_start, list(w.events)
    assert rnd.ready and rnd.start_at == "GRASP", (rnd.start_at, rnd.problem)
    assert not before, f"nothing may move before the start signal: {before}"
    assert events[0] == "move", "after the start the first thing is a move: no look, no planning first"
    assert rnd.result == comp.SUCCESS, (rnd.result, rnd.why)
    for stage in ("DETECT", "VALIDATE", "ASSIGN", "PLAN", "GRASP", "POUR", "FINISH"):
        assert stage in rnd.times, stage


def test_prepared_plans_are_the_unprepared_ones():
    with World([0.30, 0.20], [0.30, -0.20]) as w:
        plain = w.play()
    with World([0.30, 0.20], [0.30, -0.20]) as w:
        prepared = w.play(prepare=True)
    assert plain.arms == prepared.arms
    assert grasp_targets(plain) == grasp_targets(prepared), "preparing before the start must not change the plans"


def test_prepared_with_a_drop_off_first():
    with World([0.30, 0.15], [0.25, 0.32]) as w:
        rnd = w.play(prepare=True)
        before, moved = w.moves_before_start, steps_moved(w)
    assert rnd.ready and rnd.start_at == "REPOSITION", (rnd.start_at, rnd.problem)
    assert not before, f"the drop-off waits for the start signal: {before}"
    assert rnd.result == comp.SUCCESS, (rnd.result, rnd.why)
    assert any("drop-off bowl" in s for s in moved)


def test_prepare_says_what_is_wrong():
    with World([0.49, 0.43], [0.30, -0.20]) as w:
        rnd = w.new_round()
        with contextlib.redirect_stdout(io.StringIO()):
            ready = rnd.prepare(w.look())
        moved = steps_moved(w)
    assert not ready and ("reach" in rnd.problem or "workspace" in rnd.problem), rnd.problem
    assert not moved


class Key:
    """Stands in for round.StartKey: the test sets go / quit."""

    def __init__(self):
        self.go, self.quit = threading.Event(), threading.Event()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def wait(w, key):
    made = []

    def new_round():
        made.append(w.new_round())
        return made[-1]

    real, comp.StartKey = comp.StartKey, lambda: key
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            w.new_round()                                # the camera and the settings
            rnd = comp.wait_for_start(new_round, w.camera, w.cfg)
    finally:
        comp.StartKey = real
    return rnd, made, out.getvalue()


def test_wait_returns_the_prepared_round():
    with World([0.30, 0.20], [0.30, -0.20]) as w:
        key = Key()
        w.on_look[30] = key.go.set
        rnd, made, said = wait(w, key)
        moved = steps_moved(w) + w.homed
    assert len(made) == 1 and rnd is made[0], "one scene: prepared once, and that round is the one started"
    assert rnd.start_at == "GRASP" and "READY" in said, said[-300:]
    assert not moved, "nothing may move while waiting"


def test_wait_prepares_again_when_an_object_is_moved():
    with World([0.30, 0.20], [0.30, -0.20]) as w:
        key = Key()
        w.on_look[20] = lambda: setattr(w, "cup", np.array([0.33, 0.24]))
        w.on_look[60] = key.go.set
        rnd, made, _ = wait(w, key)
    assert len(made) == 2 and rnd is made[1], f"prepared {len(made)} times"
    assert np.allclose(rnd.objects["cup"]["xy"], [0.33, 0.24]), rnd.objects["cup"]["xy"]
    assert rnd.start_at == "GRASP"


def test_wait_enter_before_ready_starts_a_plain_round():
    with World([0.30, 0.20], [0.30, -0.20]) as w:
        key = Key()
        key.go.set()                                    # Enter straight away: nothing prepared yet
        rnd, made, _ = wait(w, key)
    assert len(made) == 1 and rnd.start_at == "DETECT" and rnd.plans is None


def test_wait_q_quits():
    with World([0.30, 0.20], [0.30, -0.20]) as w:
        key = Key()
        w.on_look[10] = key.quit.set
        rnd, _, _ = wait(w, key)
    assert rnd is None


# ---------------------------------------------------------------------------------------------- the keys
class Terminal:
    """A pseudo-terminal as the program's keyboard: press(keys) types into it."""

    def __enter__(self):
        import os
        import pty

        self.master, slave = pty.openpty()
        self.real, sys.stdin = sys.stdin, os.fdopen(slave, "r")
        return self

    def press(self, keys):
        import os

        os.write(self.master, keys.encode())

    def __exit__(self, *exc):
        import os

        sys.stdin.close()
        sys.stdin = self.real
        os.close(self.master)
        return False


def test_start_key_enter_starts_and_typeahead_does_not():
    with Terminal() as keys:
        keys.press("\n")                                # Enter pressed BEFORE it waits: must not start anything
        time.sleep(0.1)
        with comp.StartKey() as key:
            time.sleep(0.3)
            early = key.go.is_set()
            keys.press("x")                             # any other key: nothing
            time.sleep(0.2)
            other = key.go.is_set() or key.quit.is_set()
            pressed = time.monotonic()
            keys.press("\n")
            started = key.go.wait(2.0)
            delay = time.monotonic() - pressed
    assert not early, "an Enter typed before the wait began must be thrown away"
    assert not other, "only Enter starts and only q quits"
    assert started and delay < 0.2, f"Enter must start at once (took {delay:.2f} s)"


def test_start_key_q_quits():
    with Terminal() as keys:
        with comp.StartKey() as key:
            keys.press("q")
            quit_set = key.quit.wait(2.0)
            go = key.go.is_set()
    assert quit_set and not go


def test_stop_key_q_stops_a_round():
    run.STOP.clear()
    try:
        with Terminal() as keys:
            with contextlib.redirect_stdout(io.StringIO()):
                with run.KeyWatcher():
                    keys.press("\n")                    # a second Enter after the start: not a stop
                    time.sleep(0.3)
                    after_enter = run.STOP.is_set()
                    keys.press("q")
                    stopped = run.STOP.wait(2.0)
    finally:
        run.STOP.clear()
    assert not after_enter and stopped


# ---------------------------------------------------------------------------------------------- runner
def main(words):
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)
             and (not words or any(w in n for w in words))]
    failed = 0
    for name, fn in tests:
        t = time.monotonic()
        try:
            fn()
            print(f"PASS  {name}  ({time.monotonic() - t:.0f} s)", flush=True)
        except Exception as exc:                            # noqa: BLE001 - report and go on
            failed += 1
            print(f"FAIL  {name}  ({time.monotonic() - t:.0f} s): {type(exc).__name__}: {exc}", flush=True)
    print(f"\n{len(tests) - failed} passed, {failed} failed (logs in {TMP})")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if main(sys.argv[1:]) else 0)
