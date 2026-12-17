"""Rice pouring (Game 2, Round 1): the round as a small state machine, at the MAX speed preset, with safe stops.

run.py (in the game folder) is the program; this is what it runs. BEFORE the start signal nothing moves and
everything that can be worked out is: the poses above the pour are searched once (warm_pour_poses), and
wait_for_start() has Round.prepare() do DETECT .. PLAN for the scene as it stands. AT the start signal Round.go()
carries on from there: with both grasps planned the arms move at once. The direct round (config
competition.direct: true, the default) then moves both arms at the same time with no planning or checks on the way.

STATES (each: what it needs -> what it does -> how it knows it worked -> on failure):

  DETECT      -           camera: cup + bowl (auto.look_tries looks)    both seen        -> FAILED (nothing moved)
  VALIDATE    positions   operating volume, reach, cup standing          all inside       -> FAILED (says what to move)
  ASSIGN      positions   the recorded option (cup arm / bowl arm): fewest drop-offs, the bowl carried, not the cup
                                                                          an option plans  -> FAILED
  REPOSITION  option      an object on the other arm's side to the middle (drop-off); the camera looks again
              (skipped when not needed)                                  put down, seen   -> RECOVER
  PLAN        positions   cup: side grasp at cup.grasp_height (moved in front of its arm and regrasped when that has
                          no plan); bowl: rim from above on the line base -> centre (0 deg), else +-20 deg (logged);
                          both planned at once, each in its arm's planner process
                                                                          both plan        -> RECOVER / FAILED
  -- prepare() ends here when nothing has to be moved first (else after ASSIGN); go() starts here --
  GRASP       plans       the direct round (below): everything to the end, each arm in its own thread
  VERIFY, TRANSPORT, POUR, PUT_DOWN     the planned round only (competition.direct: false); skipped after a direct one
  FINISH      -           the round time stops here (competition.finish_look: the camera checks both on the table)
                                                                                           -> SUCCESS

THE DIRECT ROUND (competition.direct: true, the default): GRASP runs the rest of the round in two threads, one per
arm, at each job's speeds (config speeds):
  bowl arm: grasp, lift -> its hold pose [bowl ready] ... (cup clear) -> swing back, lower slowly, open, up
            [bowl down] ... (cup down) -> home
  cup arm:  grasp (missed: home, look, plan, grasp again), lift ... (bowl ready) -> straight to its recorded pour
            pose -> pour (the first pour.fast_until_deg quickly) -> swing away quickly [cup clear] -> lower
            carefully, open, up [cup down] ... (bowl down) -> home
Nothing is planned once they move: the hold and pour poses are recorded, the carries are straight joint moves, the
put-downs are a swing of the shoulder pan and straight down (put_down_arc). While the arms move the camera only
grabs (no detection); the clock has its own thread. No collision checks between the arms in the direct round: the
recorded poses keep them apart.

THE PLANNED ROUND (competition.direct: false): GRASP (together; one after the other when the objects are close),
VERIFY (cup held and not closed fully; bowl seen lifted or felt), TRANSPORT (collision-checked carries; no safe path
= failure), POUR, PUT_DOWN (planned put-downs), every move checked against the measured joints.

RESULTS: SUCCESS (poured, both resting, arms home) | FAILED_RECOVERED (a step failed; what was held was put down
by planned moves, arms home) | INTERRUPTED (q: the arms held still; then the operator chose recover / hold) |
SAFETY_STOP (a planned recovery was not possible: the arms hold still where they are, the operator takes over).
Going home is not success: only FINISH gives SUCCESS.

STOP (q): the arms hold their measured pose. Nothing is released, nothing else moves. Then the operator: r = recover
(planned put-down of what is held, home), h = hold here (torque stays on) and quit.

Logs: outputs/rice_pour_rounds.jsonl (a row per round: result, why, stage times, the speeds), outputs/
rice_pour_motion.csv (every move: commanded vs measured joints, the grasp point's height commanded vs measured),
outputs/grasp_log.csv (the grasp view), outputs/behaviour_log.jsonl (the event log), outputs/rice_pour_load_*.png
(load graph).
"""
import collections
import csv
import json
import math
import os
import sys
import threading
import time

import numpy as np

from core import arms as arm_config
from core import paths, telemetry
from monitor import clock
from rice_pour import pouring, views
from rice_pour.pouring import FOLLOWERS, ROLL, Stopped, rad

SUCCESS, FAILED_RECOVERED, INTERRUPTED, SAFETY_STOP = "SUCCESS", "FAILED_RECOVERED", "INTERRUPTED", "SAFETY_STOP"
STATES = views.STATES
BOWL_SIDES = ((0,), (20, -20))            # the bowl's rim: on the base -> centre line first, then +-20 deg
STOP_MESSAGE = "(q = STOP: both arms hold still where they are; then r = recover or h = hold)"
LOG = paths.OUTPUTS / "rice_pour_rounds.jsonl"


class MoveFailed(RuntimeError):
    """A move that matters did not arrive (a joint further than competition.move_fail_deg from its target)."""


class PlanFailed(RuntimeError):
    """No safe (collision-free) way: the move is not made."""


class GraspFailed(RuntimeError):
    """An object is not held (and could not be after the allowed retry)."""


class SceneProblem(RuntimeError):
    """The table is not as the round needs it (nothing has moved): the operator fixes it."""


class NeedsMove(RuntimeError):
    """prepare(): the grasp can only be planned after an object is moved, which waits for the start signal."""


# ---------------------------------------------------------------------------------------------- motion
class Motion:
    """Every arm move (hardware.arm.follow_path, which pouring.py's moves all use) goes through this while the round
    runs: it publishes the move / joints / moved events (the PyBullet view), pumps the state window, and records
    commanded vs measured joints and the grasp point's height (planning.kinematics, the planner's own model) for each
    move (outputs/rice_pour_motion.csv). check() raises MoveFailed when a move since mark() ended far off."""

    def __init__(self, fail_deg, pump=None):
        self.fail_deg, self.pump, self.rows, self.steps, self.lock = fail_deg, pump, [], {}, threading.Lock()
        self.original = None

    def install(self):
        import hardware.arm as ha

        if self.original is None:
            self.original = ha.follow_path
            ha.follow_path = self.follow_path

    def uninstall(self):
        import hardware.arm as ha

        if self.original is not None:
            ha.follow_path, self.original = self.original, None

    def step(self, arm, name):
        self.steps[arm] = name

    def follow_path(self, robot, path, gripper=None, **kw):
        from hardware.arm import joints_from_observation, robot_arm

        arm = robot_arm(robot)
        step = self.steps.get(arm, "move")
        telemetry.publish("move", arm=arm, step=step, path=[list(map(float, q)) for q in path], gripper=gripper)
        user, last, t0 = kw.pop("feedback_callback", None), [0.0], time.monotonic()

        def feedback(obs):
            now = time.monotonic()
            if now - last[0] >= 0.04:
                last[0] = now
                q, grip = joints_from_observation(obs, arm)
                telemetry.publish("joints", arm=arm, q=q, gripper=grip)
                if self.pump is not None:
                    self.pump()
            if user is not None:
                user(obs)

        ok = self.original(robot, path, gripper, feedback_callback=feedback, **kw)
        telemetry.publish("moved", arm=arm, step=step, ok=bool(ok))
        self.record(robot, arm, step, path[-1], ok, time.monotonic() - t0)
        return ok

    def record(self, robot, arm, step, target, ok, seconds):
        from hardware.arm import read_joints_rad
        from planning.kinematics import grasp_pose

        try:
            measured = read_joints_rad(robot)
            err = np.degrees(np.asarray(measured, float) - np.asarray(target, float))
            z_cmd, z_meas = grasp_pose(target)[0][2], grasp_pose(measured)[0][2]
        except Exception:                               # noqa: BLE001 - a record must never stop an arm
            return
        with self.lock:
            self.rows.append({"t": time.strftime("%H:%M:%S"), "arm": arm, "step": step, "ok": bool(ok),
                              "seconds": round(seconds, 2), "max_err_deg": round(float(np.abs(err).max()), 2),
                              "err_deg": [round(float(e), 2) for e in err], "z_cmd_mm": round(1000 * z_cmd, 1),
                              "z_meas_mm": round(1000 * z_meas, 1)})

    def mark(self):
        return len(self.rows)

    def check(self, since, what):
        bad = [r for r in self.rows[since:] if r["max_err_deg"] > self.fail_deg]
        if bad:
            r = bad[-1]
            raise MoveFailed(f"{what}: {r['arm']} '{r['step']}' ended {r['max_err_deg']:.1f} deg off "
                             f"(joints {r['err_deg']}, grasp point {r['z_meas_mm'] - r['z_cmd_mm']:+.0f} mm in height)")

    def save(self):
        if not self.rows:
            return
        path = paths.OUTPUTS / "rice_pour_motion.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.is_file()
        with path.open("a", newline="") as f:
            out = csv.writer(f)
            if new:
                out.writerow(["time", "arm", "step", "arrived", "seconds", "max_err_deg", "pan_err", "lift_err",
                              "elbow_err", "wrist_flex_err", "wrist_roll_err", "z_commanded_mm", "z_measured_mm"])
            for r in self.rows:
                out.writerow([r["t"], r["arm"], r["step"], int(r["ok"]), r["seconds"], r["max_err_deg"],
                              *r["err_deg"], r["z_cmd_mm"], r["z_meas_mm"]])
        self.rows = []


def hold_still(robots):
    """Every arm holds its measured pose (gripper unchanged): no release, no other move."""
    for robot in robots.values():
        robot.stopping = True
        try:
            obs = robot.get_observation()
            robot.send_action({k: v for k, v in obs.items() if k.endswith(".pos")})
        except Exception as exc:                        # noqa: BLE001 - still try the other arm
            print(f"{robot.arm_name}: could not hold ({exc})")


# ---------------------------------------------------------------------------------------------- camera
class Camera(pouring.BowlCupCamera):
    """pouring.py's camera, its picture annotated: each object's arm, the grasp points, drop-off / regrasp spots and the
    round's status (views.annotate)."""

    marks, status = [], []

    def detect(self, frame, cloud, heights):
        found, canvas = super().detect(frame, cloud, heights)
        return found, views.annotate(canvas, self.cam, self.marks, self.status)


# ---------------------------------------------------------------------------------------------- the round
class Round:
    """One round. prepare(seen) before the start signal (nothing moves), go() at it."""

    def __init__(self, robots, camera, cfg, motion, recorder=None):
        self.robots, self.camera, self.cfg, self.motion, self.rec = robots, camera, cfg, motion, recorder
        motion.fail_deg = float(cfg["competition"]["move_fail_deg"])    # every round (the direct round skips checks)
        self.auto, self.comp = cfg["auto"], cfg["competition"]
        self.objects = self.option = self.arms = self.plans = self.seen = None
        self.holds, self.taken_from, self.times, self.warnings, self.loads = {}, {}, {}, [], {}
        self.pending_operator, self.hold_and_quit, self.seen_radius = False, False, {}
        self.state, self.why, self.t0 = None, "", time.monotonic()
        self.start_at, self.problem, self.may_move = "DETECT", "", True

    # ------------------------------------------------------------------ machinery
    def say(self, what, **fields):
        telemetry.publish("rice", what=what, **fields)

    def step(self, state):
        """One state: announced, done (its method, named as the state), timed."""
        self.state = state
        self.started = started = time.monotonic()
        print(f"\n[{started - self.t0:6.1f} s] == {state}")
        self.say("state", state=state)
        self.camera.status = [f"{state.lower()}  {started - self.t0:.0f} s"]
        if self.rec is not None:
            self.rec.state = state                      # the load graph is shaded by state
        if getattr(self, state.lower())() == "skip":
            self.say("skip", state=state)
        self.times[state] = round(time.monotonic() - started, 2)

    def prepare(self, seen):
        """BEFORE the start signal, for the scene as the camera has it (seen: {"cup", "bowl"} as a look gives them):
        DETECT, VALIDATE, ASSIGN and, when nothing has to be moved first, PLAN (both grasps). Nothing moves.
        go() then starts at self.start_at: GRASP with both grasps planned, else REPOSITION / PLAN. Returns True when
        prepared; False with self.problem when the scene is not right (go() of a new round then says so)."""
        self.say("round")
        self.seen, self.may_move = seen, False
        try:
            for state in ("DETECT", "VALIDATE", "ASSIGN"):
                self.step(state)
            self.start_at = "REPOSITION"
            if not pouring.drop_offs(self.objects, self.option):
                self.say("skip", state="REPOSITION")
                self.start_at = "PLAN"
                try:
                    self.step("PLAN")
                    self.start_at = "GRASP"
                except NeedsMove as exc:
                    print(f"  {exc}: it is moved first, after the start")
                    self.plans = None
        except (SceneProblem, RuntimeError) as exc:
            self.problem = str(exc)
            self.say("fail", state=self.state, why=self.problem)
            return False
        finally:
            self.may_move = True
        return True

    def go(self):
        """THE START SIGNAL: from self.start_at (GRASP after a full prepare(); DETECT without one) to the end. The
        round's time counts from here."""
        if self.start_at == "DETECT":
            self.say("round")
        self.t0 = time.monotonic()
        clock.start()                                   # the timer in the camera window: the round's time
        self.say("go")
        try:
            for state in STATES[STATES.index(self.start_at):]:
                self.step(state)
            return self.end(SUCCESS, "")
        except Stopped:
            hold_still(self.robots)
            self.say("fail", state=self.state, why="stopped (q)")
            return self.end(INTERRUPTED, f"stopped (q) in {self.state}", operator=True)
        except SceneProblem as exc:
            self.say("fail", state=self.state, why=str(exc))
            return self.end(FAILED_RECOVERED, str(exc))
        except (MoveFailed, PlanFailed, GraspFailed, RuntimeError) as exc:
            print(f"{self.state} FAILED: {exc}")
            self.say("fail", state=self.state, why=str(exc))
            return self.end(*self.recover(str(exc)))

    def end(self, result, why, operator=False):
        # the failed step: its own time, up to the failure and its recovery (not the time since the round started)
        start = getattr(self, "started", self.t0)
        self.times[self.state] = self.times.get(self.state, round(time.monotonic() - start, 2))
        self.pending_operator = operator                # run.py asks, after the key watcher ends
        self.result, self.why = result, why
        self.seconds = round(time.monotonic() - self.t0, 1)
        self.say("result", result=result, why=why)
        print(f"\nround: {result} after {self.seconds} s" + (f" ({why})" if why else ""))
        return result

    def ask_operator(self):
        """After q (outside the key watcher): the arms hold still; True = recover, False = hold here and quit."""
        holding = [k for k, h in self.holds.items() if h is not None]
        choice = input(f"\nstopped; the arms hold still, holding: {', '.join(holding) or 'nothing'}.\n"
                       "  r = recover (planned put-down of what is held, then home)\n"
                       "  h = hold here (torque on) and quit\n> ").strip().lower()
        self.hold_and_quit = choice != "r"
        return choice == "r"

    def recover_after_stop(self):
        """The operator chose recover: planned put-downs, home. The result stays INTERRUPTED (or SAFETY_STOP when
        the recovery itself is not possible)."""
        pouring.STOP.clear()
        for robot in self.robots.values():
            robot.stopping = False
        outcome, why = self.recover(self.why)
        if outcome == SAFETY_STOP:
            self.result, self.why = SAFETY_STOP, why
            self.hold_and_quit = True
        print(f"recovery: {outcome}")

    def recover(self, why):
        """What is held is put down by PLANNED moves (near where it is, else where it was taken from); empty arms go
        home. A put-down that cannot be planned: hold still (SAFETY_STOP)."""
        from hardware.arm import go_home

        try:
            for kind in ("cup", "bowl"):
                if self.holds.get(kind) is None:
                    continue
                self.put_object_down(kind)
            for robot in self.robots.values():
                go_home(robot)
            return FAILED_RECOVERED, why
        except Stopped:
            hold_still(self.robots)
            return INTERRUPTED, why
        except Exception as exc:                        # noqa: BLE001 - recovery itself failed: hold, operator
            hold_still(self.robots)
            print(f"recovery not possible ({exc}): the arms hold still; take over by hand")
            return SAFETY_STOP, f"{why}; recovery: {exc}"

    def put_object_down(self, kind):
        """Put a held object down by a planned, collision-checked move: where it was taken from first, else where
        it is now (straight below). PlanFailed when neither plans."""
        arm, robot = self.arms[kind], self.robots[self.arms[kind]]
        others = {k: dict(v) for k, v in self.objects.items()}
        for k in others:
            if k != kind and self.holds.get(k) is not None:
                others[k]["xy"] = None                  # held up by the other arm, not on the table
        for spot in (self.taken_from.get(kind), pouring.held_centre(robot, arm, self.plans[kind])):
            if spot is None:
                continue
            try:
                place = pouring.plan_place(arm, pouring.read_q(robot), kind, others, self.plans[kind], spot, self.cfg)
            except RuntimeError:
                continue
            self.motion.step(arm, f"put {kind} down")
            mark = self.motion.mark()
            pouring.do_place(robot, place, self.plans[kind]["open"], self.holds[kind], self.cfg)
            self.motion.check(mark, f"putting the {kind} down")
            self.holds[kind] = None
            self.objects[kind]["xy"] = np.asarray(spot, float)
            self.say("arm", arm=arm, holding="")
            return
        raise PlanFailed(f"{arm}: no planned way to put the {kind} down")

    def look(self, why):
        seen = {}
        for attempt in range(self.auto["look_tries"]):
            seen = pouring.look(self.camera, self.cfg)
            if all(seen.get(k) is not None for k in ("cup", "bowl")):
                break
            print(f"  ({why}) not seen: " + ", ".join(k for k in ("cup", "bowl") if seen.get(k) is None))
        return seen

    def warn(self, text):
        print(f"  WARNING: {text}")
        self.warnings.append(text)
        self.say("warn", why=text)

    def to_table(self, arm):
        return np.linalg.inv(arm_config.arm_from_table(arm))

    def mark_plans(self):
        if not self.plans:
            return
        colours = {"cup": (0, 200, 255), "bowl": (255, 120, 0)}
        self.camera.marks = [views.grasp_mark(self.plans[k], self.to_table(self.arms[k]),
                                              f"{k}: {self.arms[k]} grasps here", colours[k]) for k in self.plans]

    # ------------------------------------------------------------------ states
    def detect(self):
        seen = self.seen if self.seen is not None else self.look("start")      # prepare(): what it was given
        missing = [k for k in ("cup", "bowl") if seen.get(k) is None]
        if missing:
            raise SceneProblem(f"not seen: {', '.join(missing)}")
        self.seen_radius = {k: seen[k].get("radius") for k in seen}
        self.objects = pouring.sizes({k: dict(v) for k, v in seen.items()}, self.cfg)
        pouring.print_objects(self.objects)
        self.taken_from = {k: np.array(v["xy"], float) for k, v in self.objects.items()}

    def validate(self):
        ws, bases = self.auto["workspace"], arm_config.bases()
        for kind, o in self.objects.items():
            x, y = o["xy"]
            if not (ws["x"][0] <= x <= ws["x"][1] and ws["y"][0] <= y <= ws["y"][1]):
                raise SceneProblem(f"the {kind} at ({x:+.3f}, {y:+.3f}) is outside the workspace x {ws['x']} "
                                   f"y {ws['y']}: move it in")
            arm = pouring.nearest_arm(o["xy"])
            reach = math.hypot(x - bases[arm]["x"], y - bases[arm]["y"])
            if reach > self.auto["max_reach"]:
                raise SceneProblem(f"the {kind} is {reach * 100:.0f} cm from {arm}: out of reach")
            top = o.get("depth_top")
            if kind == "cup" and top is not None and abs(top - o["top"]) > self.auto["standing_tol"]:
                raise SceneProblem(f"the cup's top is at {top * 100:.1f} cm, not {o['top'] * 100:.1f}: lying down?")

    def assign(self):
        try:
            self.option, self.drop_spots = pouring.choose_option(self.objects, self.cfg.get("options"), self.cfg,
                                                                 self.robots)
        except SystemExit as exc:
            raise SceneProblem(str(exc)) from exc
        self.arms = {"cup": self.option["cup_arm"], "bowl": self.option["bowl_arm"]}
        for kind, arm in self.arms.items():
            self.say("arm", arm=arm, job=f"takes the {kind}")

    def reposition(self):
        moves = pouring.drop_offs(self.objects, self.option)
        if not moves:
            return "skip"
        for kind, carrier in moves:
            spot = (self.drop_spots or {}).get(kind)
            if spot is None:
                spot = pouring.plan_drop_off(self.robots, self.objects, self.cfg, kind, carrier)
            self.say("arm", arm=carrier, job=f"drop-off: the {kind} to the middle")
            self.motion.step(carrier, f"drop-off {kind}")
            mark = self.motion.mark()
            pouring.move_object(self.robots, self.camera, self.objects, self.cfg, kind, carrier, spot,
                                f"it is on {carrier}'s side and {self.arms[kind]} takes it")
            self.motion.check(mark, f"the {kind}'s drop-off")
            self.taken_from[kind] = np.array(self.objects[kind]["xy"], float)
        return None

    def final(self, kind, objects=None):
        """The final grasp plan: the cup from the side at cup.grasp_height; the bowl's rim from above, on the line
        base -> centre (0 deg) first, +-20 deg only when that has no plan (logged)."""
        arm, objects = self.arms[kind], objects or self.objects
        q = pouring.start_q(self.robots, arm)
        if kind == "cup":
            return pouring.plan_grasp(arm, q, "cup", objects, self.cfg, how="level",
                                  roll=math.radians(self.option["cup"]["grasp_roll_deg"]))
        error = None
        for sides in BOWL_SIDES:
            try:
                plan = pouring.plan_grasp(arm, q, "bowl", objects, self.cfg, how="rim", sides=sides,
                                      hold_roll=math.radians(self.option["bowl"]["hold"][ROLL]),
                                      recorded_flip=bool(self.option["bowl"].get("flip", True)))
            except RuntimeError as exc:
                error = exc
                continue
            centre, g = plan["centre"], plan["grasp"][:2]
            side = math.degrees(pouring.wrap(math.atan2(*(g - centre)[::-1]) - math.atan2(-centre[1], -centre[0])))
            print(f"  bowl grasp: {side:+.0f} deg round the rim from the base -> centre line")
            if abs(side) > 1:
                self.warn(f"bowl grasped {side:+.0f} deg off the base -> centre line (0 deg had no plan)")
            plan["side_deg"] = side
            return plan
        raise error

    def plan(self):
        self.plans = {}
        for kind in ("cup", "bowl"):
            try:
                self.plans[kind] = self.final(kind)
            except RuntimeError as exc:
                if kind != "cup":
                    raise
                if not self.may_move:                   # prepare(): moving it waits for the start signal
                    raise NeedsMove(str(exc)) from exc
                print(exc)                              # the cup: in front of its arm, then the side grasp again
                arm = self.arms["cup"]
                spot = pouring.regrasp_spot(self.robots, self.objects, self.cfg, "cup", arm, self.final)
                self.say("arm", arm=arm, job="moving the cup in front of it to regrasp")
                self.motion.step(arm, "regrasp cup")
                mark = self.motion.mark()
                # carrying the heavy cup the elbow sags: the moves settle fully here (a short settle left it ~6 deg
                # short)
                from hardware.arm import MOTION

                settle = MOTION.get("settle_timeout", 3.0)
                MOTION["settle_timeout"] = max(settle, self.cfg["grasp_approach"]["settle_timeout"])
                try:
                    pouring.move_object(self.robots, self.camera, self.objects, self.cfg, "cup", arm, spot,
                                        "no side grasp at its height where it stands")
                finally:
                    MOTION["settle_timeout"] = settle
                self.motion.check(mark, "moving the cup to regrasp it")
                self.taken_from["cup"] = np.array(self.objects["cup"]["xy"], float)
                self.plans = {}
                return self.plan()
        apart = float(np.linalg.norm(self.objects["cup"]["xy"] - self.objects["bowl"]["xy"]))
        self.sequential = apart < (pouring.footprint("cup", self.objects, self.cfg)
                                   + pouring.footprint("bowl", self.objects, self.cfg)
                                   + self.comp["together_clearance"])
        print(f"  cup and bowl {apart * 100:.0f} cm apart: grasped "
              + ("one after the other (cup first)" if self.sequential else "together"))
        self.mark_plans()

    def grasp(self):
        from hardware.arm import on_every_arm

        if self.comp.get("direct"):
            return self.direct()
        if not self.sequential:
            self.plan_ahead()                           # TRANSPORT's poses and carries, planned while they grasp
            on_every_arm({self.arms[k]: self.robots[self.arms[k]] for k in ("cup", "bowl")},
                         lambda name, robot: self.grasp_one("cup") if name == self.arms["cup"] else self.bowl_on())
            return
        self.grasp_one("cup")
        if self.holds.get("cup") is not None:          # the bowl planned again around the lifted cup
            lifted = {k: dict(v) for k, v in self.objects.items()}
            lifted["cup"]["top"] = lifted["cup"]["top"] + self.cfg["cup"]["lift"]
            self.plans["bowl"] = self.final("bowl", lifted)
        self.plan_ahead()
        self.grasp_one("bowl")

    def direct(self):
        """competition.direct: both arms at once, no collision planning, no checks. The bowl arm: grasp, lift,
        straight to its recorded hold pose. The cup arm: grasp, lift, waits only until the bowl is there, straight to
        above its recorded pour pose. (The poses above the pour are worked out while they grasp.)"""
        from hardware.arm import on_every_arm

        self.motion.fail_deg = float("inf")             # no move checks
        self.hold_pose = rad(self.option["bowl"]["hold"])
        self.hold_pose[ROLL] = self.plans["bowl"]["hold_roll"]
        self.start = rad(self.option["cup"]["pour_start"])
        poses, p = {}, self.cfg["pour"]

        def work():
            poses["above"] = pouring.pour_above(self.arms["cup"], self.start, self.cfg)
            poses["up"] = (pouring.pose_above(self.arms["cup"], pouring.pour_end_pose(self.option["cup"], self.cfg),
                                          p["lift_tilted"]) if p.get("lift_tilted") else None)

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        self.plan_put_downs_ahead()
        bowl_there = threading.Event()

        after_lift = self.comp.get("cup_waits_for", "lift") == "lift"

        def bowl():
            try:
                self.grasp_one("bowl")
                if after_lift:
                    bowl_there.set()                    # the cup arm goes on: the bowl is up, on its way
                self.say("arm", arm=self.arms["bowl"], job="bowl to its hold pose")
                self.direct_move("bowl", self.hold_pose)
            finally:
                bowl_there.set()                        # never leave the cup arm waiting

        def cup():
            self.grasp_one("cup")
            worker.join()
            self.above, self.up = poses["above"], poses["up"]
            bowl_there.wait()
            if self.holds.get("cup") is not None:
                self.say("arm", arm=self.arms["cup"], job="cup above the pour pose")
                self.direct_move("cup", self.above)
                self.cup_above = True

        on_every_arm({self.arms["cup"]: self.robots[self.arms["cup"]],
                      self.arms["bowl"]: self.robots[self.arms["bowl"]]},
                     lambda name, robot: cup() if name == self.arms["cup"] else bowl())
        self.direct_done = True

    def plan_put_downs_ahead(self):
        """The put-downs (from the bowl's hold pose and above the pour), planned NOW in another process while the arms
        work: in a thread it took the CPU from the arms' threads (pauses). PUT_DOWN uses them; a part that could not
        be planned is planned there, as before."""
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        above = pouring.pour_above(self.arms["cup"], self.start, self.cfg)      # kept since startup: no search
        self.later = {}
        pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
        future = pool.submit(pouring.plan_put_downs, self.plans, self.objects, self.cfg, self.arms,
                             {self.arms["bowl"]: self.hold_pose, self.arms["cup"]: above})
        later = self.later

        class Planned:
            def join(self):
                try:
                    later.update(future.result(timeout=60))
                except Exception as exc:                # noqa: BLE001 - planned at PUT_DOWN instead
                    print(f"  the put-downs planned ahead failed ({exc}): planning them now")
                finally:
                    pool.shutdown(wait=False)

        self.planner = Planned()

    def direct_move(self, kind, q):
        """Straight in joint space to q, holding `kind`: no planning, no check."""
        from hardware.arm import follow_path

        arm = self.arms[kind]
        self.motion.step(arm, f"carry {kind}")
        follow_path(self.robots[arm], [pouring.read_q(self.robots[arm]), list(q)], self.holds.get(kind),
                    speed=self.cfg["carry_speed"], **self.carry_motion())

    def bowl_on(self):
        """The bowl arm: grasp, lift and straight on to its hold pose (the carry planned ahead, the cup and its arm
        avoided as they are on the table and lifted), not waiting for the cup arm."""
        self.grasp_one("bowl")
        if self.holds.get("bowl") is None or not self.comp.get("bowl_straight_on", True):
            return
        ahead = self.take_ahead()
        if ahead.get("bowl_path") is None:
            return                                      # TRANSPORT carries it, as before
        self.say("arm", arm=self.arms["bowl"], job="bowl to its hold pose")
        try:
            self.safe_carry("bowl", ahead["hold"], "cup", [], path=ahead["bowl_path"])
        except PlanFailed:
            return                                      # TRANSPORT tries again, as before
        self.bowl_at_hold = True

    def carry_motion(self):
        """follow_path settings for moves holding something: carry_accel (gentler starts and stops than the
        preset's: the bowl's thin rim slips under a hard jerk)."""
        a = self.cfg.get("carry_accel")
        return {"accel": float(a)} if a else {}

    def plan_ahead(self):
        """In a thread while the arms grasp: what TRANSPORT needs (the bowl's hold pose, the poses above the pour, the
        bowl's and the cup's carries) planned from the planned LIFT poses, so the arms go on without a pause after
        lifting. TRANSPORT uses it only for these same grasp plans (a retried grasp plans live again)."""
        plans = dict(self.plans)
        ahead = {"plans": {k: id(v) for k, v in plans.items()}}
        self.ahead = ahead

        def work():
            try:
                arm_cup, arm_bowl = self.arms["cup"], self.arms["bowl"]
                hold = rad(self.option["bowl"]["hold"])
                hold[ROLL] = plans["bowl"]["hold_roll"]
                start = rad(self.option["cup"]["pour_start"])
                p = self.cfg["pour"]
                ahead.update(hold=hold, start=start, above=pouring.pour_above(arm_cup, start, self.cfg),
                             up=pouring.pose_above(arm_cup, pouring.pour_end_pose(self.option["cup"], self.cfg),
                                               p["lift_tilted"]) if p.get("lift_tilted") else None)
                cup_lift = dict(plans["cup"]["steps"])["lift"][-1]
                bowl_lift = dict(plans["bowl"]["steps"])["lift"][-1]
                centre, _ = pouring.centre_from_q(cup_lift, plans["cup"])
                cup_xy = (np.linalg.inv(arm_config.arm_from_table(arm_cup)) @ np.array([*centre, 0.0, 1.0]))[:2]
                # the bowl may go while the cup arm still grasps: the cup avoided from the table up to lifted
                m = self.cfg["avoid_margin"]
                cup_col = [(cup_xy, pouring.footprint("cup", self.objects, self.cfg) + m,
                            self.objects["cup"]["top"] + self.cfg["cup"]["lift"] + m, 0.0)]
                ahead["bowl_path"] = pouring.plan_carry(arm_bowl, bowl_lift, hold, "bowl", plans["bowl"], self.objects,
                                                    self.cfg, arm_cup, cup_lift, cup_col)
                ahead["cup_path"] = pouring.plan_carry(arm_cup, cup_lift, ahead["above"], "cup", plans["cup"],
                                                   self.objects, self.cfg, arm_bowl, hold, [])
            except Exception as exc:                    # noqa: BLE001 - TRANSPORT then plans live, as before
                ahead["error"] = exc

        ahead["thread"] = threading.Thread(target=work, daemon=True)
        ahead["thread"].start()

    def hanging(self, xy):
        """The cup hanging in its gripper, lifted: its body from the lift height up (+ margin round it and above)."""
        m, lift = self.cfg["avoid_margin"], self.cfg["cup"]["lift"]
        return [(xy, pouring.footprint("cup", self.objects, self.cfg) + m, self.objects["cup"]["top"] + m,
                 max(lift - m / 2, 0.0))]

    def take_ahead(self):
        """plan_ahead's result when it was planned for the grasp plans in use now, else {}."""
        ahead = getattr(self, "ahead", None)
        if not ahead:
            return {}
        ahead["thread"].join()
        if ahead.get("error") is not None:
            print(f"  planned ahead failed ({ahead['error']}): planning now")
        same = all(ahead["plans"].get(k) == id(self.plans.get(k)) for k in ("cup", "bowl"))
        return ahead if same and ahead.get("error") is None else {}

    def grasp_one(self, kind):
        """Turn the wrist, approach, close (holding by current / stall), lift; every move checked; a grasp-log row
        (the grasp view). self.holds[kind]: the gripper hold, None when missed (backed out)."""
        from hardware.arm import follow_path, read_joints_rad
        from hardware.gripper import read_gripper_current_ma

        arm, plan, c = self.arms[kind], self.plans[kind], self.cfg[kind]
        robot = self.robots[arm]
        steps = dict(plan["steps"])
        telemetry.publish("plan", arm=arm, task=f"rice {kind}", plans=[(s, [list(map(float, q)) for q in p])
                                                                       for s, p in plan["steps"]],
                          target=[float(v) for v in self.objects[kind]["xy"]] + [0.0], grasp_z=float(plan["grasp"][2]),
                          goal=None)
        self.say("arm", arm=arm, job=f"grasping the {kind}")
        mark = self.motion.mark()
        self.motion.step(arm, "above shape")
        # the wrist turns to the grasp roll WHILE the arm moves (not on the spot first)
        follow_path(robot, pouring.turning_path(read_joints_rad(robot), plan["steps"][0][1]), plan["open"],
                    speed=self.cfg["move_speed"])
        self.motion.step(arm, "grasp")
        # the last few cm in: slow and settled fully, at every speed preset (fast, it knocks the cup and stops short)
        a = self.cfg["grasp_approach"]
        speed = a.get(f"{kind}_speed", a["speed"])      # the bowl needs less care than the cup
        pouring.straight(robot, steps["grasp"][-1], plan["open"], speed, accel=speed * 2,
                     settle_timeout=a.get(f"{kind}_settle_timeout", a["settle_timeout"]))
        self.motion.check(mark, f"{arm} approaching the {kind}")
        reached = read_joints_rad(robot)
        before = self.rec.load(arm) if self.rec else float("nan")
        grasped, hold = pouring.close_on(robot, c)
        current = read_gripper_current_ma(robot)
        views.log_grasp(arm, kind, plan, reached, grasped, current, self.to_table(arm))
        if not grasped:
            self.motion.step(arm, "back off")
            pouring.straight(robot, plan["steps"][0][1][-1], plan["open"], self.cfg["move_speed"] / 2)
            self.holds[kind] = None
            self.loads[kind] = (before, float("nan"))
            return
        self.holds[kind] = hold
        self.motion.step(arm, "lift")
        mark = self.motion.mark()
        pouring.straight(robot, steps["lift"][-1], hold, c.get("lift_speed") or self.cfg["carry_speed"] / 2,
                     **self.carry_motion())
        self.motion.check(mark, f"{arm} lifting the {kind}")
        after = self.rec.load(arm) if self.rec else float("nan")
        self.loads[kind] = (before, after)
        self.say("arm", arm=arm, holding=kind)

    def verify(self):
        from hardware.arm import go_home

        # the cup: a miss is real; home (out of view), look again, plan, once more per cup.retries
        tries = 0
        while self.holds.get("cup") is None:
            if tries >= self.cfg["cup"]["retries"]:
                raise GraspFailed(f"the cup was missed {tries + 1} times")
            tries += 1
            print(f"the cup was missed: looking again and grasping once more ({tries}/{self.cfg['cup']['retries']})")
            go_home(self.robots[self.arms["cup"]])
            pouring.redetect(self.camera, self.objects, self.cfg)
            self.taken_from["cup"] = np.array(self.objects["cup"]["xy"], float)
            self.plans["cup"] = self.final("cup")
            self.grasp_one("cup")
        if self.cup_gone():
            self.holds["cup"] = None
            raise GraspFailed("the cup's gripper closed fully after the lift: the cup slipped out")
        # the bowl: confirmed by the camera (its rim seen bigger by the lift), else by its arm's load; off
        # (competition.check_bowl: false): grasped = held, straight on (the check looks with the camera: slow)
        if not self.comp.get("check_bowl", True):
            print("  bowl: taken as held (competition.check_bowl off)")
            return
        ok, how = self.bowl_lifted()
        print(f"  bowl: {'confirmed' if ok else 'NOT confirmed'} ({how})")
        if not ok:
            self.set_back_down("bowl")
            self.plans["bowl"] = self.final("bowl")
            self.grasp_one("bowl")
            ok, how = self.bowl_lifted()
            print(f"  bowl, second grasp: {'confirmed' if ok else 'NOT confirmed'} ({how})")
            if not ok:
                raise GraspFailed(f"the bowl is not confirmed held after two grasps ({how})")

    def cup_gone(self):
        empty = self.cfg["cup"].get("empty_below")
        if empty is None:
            return False
        return float(self.robots[self.arms["cup"]].get_observation()["gripper.pos"]) <= empty

    def bowl_lifted(self):
        """(confirmed, how). Camera: seen from above, a rim lifted by `lift` looks bigger at its own plane by
        (H - top) / (H - top - lift) (H the camera's height): at least half that rise = lifted. Without a usable
        picture: the bowl arm's load rose by auto.min_lift_ma.bowl."""
        if self.holds.get("bowl") is None:
            return False, "the gripper did not close on it"
        lift = self.cfg["bowl"]["lift"]
        frac = float(self.cfg["competition"].get("bowl_lift_fraction", 0.5))
        notes = []
        if self.seen_radius.get("bowl"):
            seen = pouring.look(self.camera, self.cfg).get("bowl")
            if seen is not None and seen.get("radius"):
                # the outline is fitted at the rim's plane on the table: lifted, the rim is nearer and looks bigger
                h, top = float(self.camera.to_table[2, 3]), self.objects["bowl"]["top"]
                expected = (h - top) / (h - top - lift)
                ratio = seen["radius"] / self.seen_radius["bowl"]
                note = (f"camera: rim {ratio:.3f}x, lifted {expected:.3f}x expected, needs "
                        f"{1 + frac * (expected - 1):.3f}x")
                if ratio >= 1 + frac * (expected - 1):
                    return True, note
                notes.append(note)                  # the gripper hides part of the rim: ask the load too
        before, after = self.loads.get("bowl", (float("nan"), float("nan")))
        if np.isfinite(before) and np.isfinite(after):
            need = self.auto["min_lift_ma"]["bowl"]
            notes.append(f"load {after - before:+.0f} mA (at least {need})")
            return after - before >= need, "; ".join(notes)
        if notes:
            return False, notes[0]
        return True, "no picture of it and no load reading: taken as held (assume_held)"

    def set_back_down(self, kind):
        """Lower straight back to the grasp pose, open, back off (an object not confirmed held)."""
        arm, plan = self.arms[kind], self.plans[kind]
        robot, steps = self.robots[arm], dict(plan["steps"])
        self.motion.step(arm, "back off")
        pouring.straight(robot, steps["grasp"][-1], self.holds[kind], self.cfg["carry_speed"] / 2)
        pouring.set_gripper(robot, plan["open"])
        pouring.straight(robot, plan["steps"][0][1][-1], plan["open"], self.cfg["move_speed"] / 2)
        self.holds[kind] = None
        self.say("arm", arm=arm, holding="")

    def safe_carry(self, kind, q_to, other_kind, columns, path=None):
        """A collision-checked carry (pouring.plan_carry: straight when free, else a planned path; or `path`, planned
        ahead). No safe path: PlanFailed (never a straight move on faith)."""
        from hardware.arm import follow_path

        arm, robot = self.arms[kind], self.robots[self.arms[kind]]
        other = self.arms[other_kind]
        if path is None:
            path = pouring.plan_carry(arm, pouring.read_q(robot), q_to, kind, self.plans[kind], self.objects,
                                      self.cfg, other, pouring.read_q(self.robots[other]), columns)
        if path is None:
            raise PlanFailed(f"{arm}: no collision-free way to carry the {kind}")
        self.motion.step(arm, f"carry {kind}")
        mark = self.motion.mark()
        follow_path(robot, path, self.holds[kind], speed=self.cfg["carry_speed"], **self.carry_motion())
        self.motion.check(mark, f"carrying the {kind}")

    def cup_wait_pose(self):
        """(TABLE xy, joints) of a level pose over the cup arm's own side: its side grasp's lift pose at regrasp_xy."""
        arm = self.arms["cup"]
        xy = np.array(self.cfg["regrasp_xy"][arm], float)
        aside = {k: dict(v) for k, v in self.objects.items()}
        aside["cup"]["xy"], aside["bowl"]["xy"] = xy, None
        plan = pouring.plan_grasp(arm, pouring.read_q(self.robots[arm]), "cup", aside, self.cfg, how="level",
                                  roll=math.radians(self.option["cup"]["grasp_roll_deg"]))
        return xy, dict(plan["steps"])["lift"][-1]

    def transport(self):
        if getattr(self, "direct_done", False):
            if not getattr(self, "cup_above", False):   # the cup was grasped again in VERIFY
                self.direct_move("cup", self.above)
            if getattr(self, "planner", None) is not None:
                return                                  # the put-downs: planned ahead in another process
            self.later = {}                             # the put-downs, planned while the cup pours
            self.planner = threading.Thread(target=lambda: self.later.update(pouring.plan_put_downs(
                self.plans, self.objects, self.cfg, self.arms,
                {self.arms["bowl"]: self.hold_pose, self.arms["cup"]: self.above})), daemon=True)
            self.planner.start()
            return
        cup = self.robots[self.arms["cup"]]
        ahead = self.take_ahead()
        if ahead:
            self.hold_pose = ahead["hold"]
        else:
            self.hold_pose = rad(self.option["bowl"]["hold"])
            self.hold_pose[ROLL] = self.plans["bowl"]["hold_roll"]
        cup_xy = pouring.held_centre(cup, self.arms["cup"], self.plans["cup"])
        self.say("arm", arm=self.arms["bowl"], job="bowl to its hold pose")
        hanging = self.hanging
        try:
            if not getattr(self, "bowl_at_hold", False):     # else: it went straight on after its grasp
                self.safe_carry("bowl", self.hold_pose, "cup", hanging(cup_xy), path=ahead.get("bowl_path"))
        except PlanFailed:
            # close objects: the cup (and its arm) stand where the bowl must go: the cup aside first, over its own
            # side (above its regrasp spot, level), then the bowl
            wait_xy, wait_q = self.cup_wait_pose()
            print(f"  the bowl's way is blocked by the cup: the cup aside to ({wait_xy[0]:+.3f}, {wait_xy[1]:+.3f}) first")
            self.say("arm", arm=self.arms["cup"], job="cup aside, out of the bowl's way")
            self.safe_carry("cup", wait_q, "bowl", [])
            self.cup_moved_aside = True                 # the cup's carry planned ahead started elsewhere
            self.safe_carry("bowl", self.hold_pose, "cup", hanging(wait_xy))
        if ahead:
            self.start, self.above, self.up = ahead["start"], ahead["above"], ahead["up"]
        else:
            self.start = rad(self.option["cup"]["pour_start"])
            self.above = pouring.pour_above(self.arms["cup"], self.start, self.cfg)
            p = self.cfg["pour"]
            tilted = pouring.pour_end_pose(self.option["cup"], self.cfg)
            self.up = pouring.pose_above(self.arms["cup"], tilted, p["lift_tilted"]) if p.get("lift_tilted") else None
        cup_path = ahead.get("cup_path") if ahead and not getattr(self, "cup_moved_aside", False) else None
        self.later = {}                                 # the put-downs, planned while the cup pours
        self.planner = threading.Thread(target=lambda: self.later.update(pouring.plan_put_downs(
            self.plans, self.objects, self.cfg, self.arms,
            {self.arms["bowl"]: self.hold_pose, self.arms["cup"]: self.above})), daemon=True)
        self.planner.start()
        self.say("arm", arm=self.arms["cup"], job="cup above the pour pose")
        self.safe_carry("cup", self.above, "bowl", [], path=cup_path)
        if self.cup_gone():
            self.holds["cup"] = None
            raise GraspFailed("the cup's gripper closed fully on the way: the cup was dropped")

    def pour(self):
        arm, cup = self.arms["cup"], self.robots[self.arms["cup"]]
        self.say("arm", arm=arm, job="pouring")
        mark = self.motion.mark()
        self.motion.step(arm, "pour pose")
        pouring.straight(cup, self.start, self.holds["cup"], self.cfg["carry_speed"] / 2)
        self.motion.check(mark, "down onto the pour pose")
        self.motion.step(arm, "pour")
        pouring.pour(cup, self.option["cup"], self.holds["cup"], self.cfg, up=self.up)
        self.motion.step(arm, "up")                     # away from the bowl at once: the rice is out
        away = self.cfg["pour"].get("back_speed") or self.cfg["carry_speed"] / 2
        pouring.straight(cup, self.above, self.holds["cup"], away, accel=away * 2)
        self.motion.check(mark, "the pour")

    def put_down(self):
        self.planner.join()
        if self.comp.get("put_down_together", True) and all(self.later.get(k) is not None for k in ("bowl", "cup")):
            # both planned (the cup's spot clear of the bowl's): both arms put down and go home at the same time
            from hardware.arm import on_every_arm

            kind_of = {self.arms[k]: k for k in ("bowl", "cup")}
            on_every_arm({a: self.robots[a] for a in kind_of}, lambda name, robot: self.put_one_down(kind_of[name]))
            return
        for kind in ("bowl", "cup"):
            self.put_one_down(kind)

    def put_one_down(self, kind):
        from hardware.arm import go_home

        arm, robot = self.arms[kind], self.robots[self.arms[kind]]
        self.say("arm", arm=arm, job=f"putting the {kind} down")
        if self.later.get(kind) is not None:
            spot, place = self.later[kind]
            self.motion.step(arm, f"put {kind} down")
            mark = self.motion.mark()
            pouring.do_place(robot, place, self.plans[kind]["open"], self.holds[kind], self.cfg)
            self.motion.check(mark, f"putting the {kind} down")
            self.holds[kind] = None
            self.objects[kind]["xy"] = np.asarray(spot, float)
            self.say("arm", arm=arm, holding="")
        else:
            self.put_object_down(kind)
        self.motion.step(arm, "home")
        go_home(robot)

    def finish(self):
        """FINISH: both resting on the table (the camera), the cup standing; the round's time is this moment."""
        if not self.comp.get("finish_look", True):
            return
        seen = pouring.look(self.camera, self.cfg)
        for kind in ("cup", "bowl"):
            o = seen.get(kind)
            if o is None:
                self.warn(f"the {kind} is not seen after the put-down")
                continue
            off = float(np.linalg.norm(o["xy"] - self.objects[kind]["xy"]))
            if off > self.auto["put_tol"]:
                self.warn(f"the {kind} is {off * 100:.1f} cm from where it was put")
            top = o.get("depth_top")
            if kind == "cup" and top is not None and abs(top - self.objects["cup"]["top"]) > self.auto["standing_tol"]:
                self.warn(f"the cup looks tipped over (its top at {top * 100:.1f} cm)")


# ---------------------------------------------------------------------------------------------- before the rounds
def warm_pour_poses(cfg):
    """Every recorded option's poses above its pour start and above its tilted pour pose (pouring.pose_above keeps them)."""
    p = cfg["pour"]
    for name, option in (cfg.get("options") or {}).items():
        cup = option.get("cup") or {}
        arm = option.get("cup_arm") or name.replace("cup_", "", 1)
        if not cup.get("pour_start") or arm not in FOLLOWERS:
            continue
        print(f"{name}: the poses above the pour (once) ...", flush=True)
        pouring.pour_above(arm, rad(cup["pour_start"]), cfg)
        if p.get("lift_tilted"):
            pouring.pose_above(arm, pouring.pour_end_pose(cup, cfg), p["lift_tilted"])


def speeds_in_use(cfg) -> dict:
    """The speed preset config `speed` names (config speed_presets; max by default) set into cfg and the arms'
    motion settings, printed once and logged with every round. The pour itself (pour.speed, pour.hold) is the same
    at every preset, so a faster round does not spill."""
    from hardware.arm import MOTION

    name = cfg.get("speed") or "config"
    s = {"move_speed": float(cfg["move_speed"]), "carry_speed": float(cfg["carry_speed"]),
         "pour_speed": float(cfg["pour"]["speed"]), "pour_hold": float(cfg["pour"]["hold"]),
         "accel": float(MOTION["accel"]), "home_speed": float(MOTION["speed"]),
         "settle_timeout": float(MOTION.get("settle_timeout", 3.0)), "max_lag": float(MOTION["max_lag"])}
    if name != "config":
        presets = cfg.get("speed_presets") or {}
        if name not in presets:
            raise SystemExit(f"config/rice_pour.yaml speed: {name}: no such preset ({', '.join(presets) or 'none'})")
        s.update({k: float(v) for k, v in presets[name].items()
                  if k in ("move_speed", "carry_speed", "accel", "home_speed", "settle_timeout", "max_lag")})
    cfg["move_speed"], cfg["carry_speed"] = s["move_speed"], s["carry_speed"]
    MOTION.update(accel=s["accel"], speed=s["home_speed"], settle_timeout=s["settle_timeout"], max_lag=s["max_lag"])
    s = {k: round(v, 2) for k, v in s.items()}
    s["name"] = name
    print(f"speed: {name}  (moves {s['move_speed']} deg/s, carrying {s['carry_speed']} deg/s, pour "
          f"{s['pour_speed']} deg/s, hold {s['pour_hold']} s, accel {s['accel']} deg/s^2, home {s['home_speed']} "
          f"deg/s, settle <= {s['settle_timeout']} s, max lag {s['max_lag']} deg)")
    return s


# ---------------------------------------------------------------------------------------------- waiting for the start
class StartKey:
    """While waiting for the start: Enter sets go, q sets quit (no Enter needed). Only keys pressed while it waits
    count: what was typed before is thrown away. Restores the terminal afterwards."""

    def __enter__(self):
        self.go, self.quit, self.done, self.fd = threading.Event(), threading.Event(), threading.Event(), None
        if sys.stdin.isatty():
            import termios
            import tty

            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
            termios.tcflush(self.fd, termios.TCIFLUSH)
        self.thread = threading.Thread(target=self._watch if self.fd is not None else self._line, daemon=True)
        self.thread.start()
        return self

    def _watch(self):
        import select

        while not self.done.is_set():
            ready, _, _ = select.select([self.fd], [], [], 0.02)
            if not ready:
                continue
            key = os.read(self.fd, 1).decode(errors="ignore")
            if key in ("\n", "\r"):
                self.go.set()
                return
            if key.lower() == "q" or key == "":
                self.quit.set()
                return

    def _line(self):                                    # not a terminal: a line (empty = go, q or the end = quit)
        line = sys.stdin.readline()
        (self.quit if line == "" or line.strip().lower() == "q" else self.go).set()

    def __exit__(self, *exc):
        self.done.set()
        if self.fd is not None:
            import termios

            self.thread.join()
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
        return False


class Scene:
    """The bowl and the cup while waiting for the start: the last cfg["frames"] camera frames' detections (from the
    live camera's own thread; a plain camera: one frame looked at per update()); seen() is their median, as a look
    of that many frames gives it."""

    def __init__(self, camera, cfg):
        self.camera, self.cfg, self.count = camera, cfg, max(1, cfg["frames"])
        self.frames = collections.deque(maxlen=self.count)

    def update(self):
        if hasattr(self.camera, "newest"):              # LiveCamera: what its thread has detected lately
            self.frames = self.camera.newest(self.count)
            time.sleep(0.03)
        else:
            self.frames.append(pouring.look(self.camera, self.cfg, frames=1, quiet=True))

    def seen(self):
        """{"cup" / "bowl": the median over the kept frames, or None when fewer than half of them saw it}; None
        while fewer than cfg["frames"] frames are kept."""
        if len(self.frames) < self.count:
            return None
        return {k: pouring.median_of([f[k] for f in self.frames if f.get(k) is not None], len(self.frames))
                for k in ("cup", "bowl")}

    def steady(self, seen, tol):
        """Nobody is moving them: every kept frame has the cup and the bowl within tol of seen [m]."""
        return all(np.linalg.norm(f[k]["xy"] - seen[k]["xy"]) <= tol
                   for f in self.frames for k in ("cup", "bowl") if f.get(k) is not None)


def moved(seen, before):
    """How far the cup or the bowl is from where `before` has it [m] (the larger of the two)."""
    return max(float(np.linalg.norm(seen[k]["xy"] - before[k]["xy"])) for k in ("cup", "bowl"))


def wait_for_start(new_round, camera, cfg, pump=lambda: None):
    """Until the start signal (Enter) the scene is watched (Scene), and each time the bowl and the cup stand still
    somewhere new a round is prepared for them (Round.prepare: who takes what, both grasps planned; nothing moves).
    Enter returns at once: the prepared round when there is one for the scene as it is now (go() then starts with
    the grasps), else a new one (go() then looks and plans itself). q returns None."""
    ready, scene, rnd, shown = cfg["ready"], Scene(camera, cfg), None, None

    def status(text):
        nonlocal shown
        camera.status = [text]
        if text != shown:
            shown = text
            print(f"\n>>> {text}", flush=True)

    status("looking for the cup and the bowl (Enter = START, q = quit)")
    with StartKey() as key:
        while not key.quit.is_set():
            if key.go.is_set():
                return rnd if rnd is not None and not rnd.problem else new_round()
            scene.update()
            pump()
            seen = scene.seen()
            if seen is None:
                continue
            missing = [k for k in ("cup", "bowl") if seen[k] is None]
            if missing:
                rnd = None
                status(f"NOT READY: not seen: {', '.join(missing)} (Enter = start anyway, q = quit)")
            elif rnd is None or moved(seen, rnd.seen) > ready["moved"]:
                rnd = None
                if not scene.steady(seen, ready["steady"]):
                    status("NOT READY: the cup or the bowl is moving (Enter = start anyway, q = quit)")
                    continue
                status("preparing: who takes what, the grasps")
                rnd = new_round()
                if rnd.prepare(seen):
                    first = {"GRASP": "the arms go straight to the grasps", "PLAN": "the cup is moved first",
                             "REPOSITION": "a drop-off in the middle first"}[rnd.start_at]
                    status(f"READY: cup -> {rnd.arms['cup']}, bowl -> {rnd.arms['bowl']}; {first}. "
                           "Enter = START, q = quit")
                else:
                    status(f"NOT READY: {rnd.problem} (Enter = start anyway, q = quit)")
    return None


# ---------------------------------------------------------------------------------------------- after a round
def time_points(seconds):
    """The round's time bonus (rule 5.8.1.111 D): 10 points at <= 45 s, 8 <= 60, 6 <= 75, 4 <= 90, 2 <= 120."""
    return 10 if seconds <= 45 else 8 if seconds <= 60 else 6 if seconds <= 75 else 4 if seconds <= 90 else \
        2 if seconds <= 120 else 0


def log_round(rnd, speeds=None):
    """A row for the round in outputs/rice_pour_rounds.jsonl. prepared_to: the state go() started at (GRASP: both
    grasps were planned before the start signal)."""
    LOG.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "result": rnd.result, "why": rnd.why,
           "seconds": rnd.seconds, "stages_s": rnd.times, "warnings": rnd.warnings,
           "arms": rnd.arms, "sequential": getattr(rnd, "sequential", None),
           "bowl_side_deg": (rnd.plans or {}).get("bowl", {}).get("side_deg") if rnd.plans else None,
           "speed": speeds, "prepared_to": rnd.start_at,
           "time_points": time_points(rnd.seconds) if rnd.result == SUCCESS else None}
    with LOG.open("a") as f:
        f.write(json.dumps(row, default=float) + "\n")
    return row
