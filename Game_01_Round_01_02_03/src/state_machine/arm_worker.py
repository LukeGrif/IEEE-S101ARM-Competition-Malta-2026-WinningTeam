"""The state machine of one arm: task after task from the coordinator, each attempt a behaviour tree (locate the
object and its bin, plan, grasp or back off, carry, release, home, verify the drop).

    worker = threading.Thread(target=arm_worker, args=(arm, robot, coordinator, marks, last_q, args, io,
                                                       handoff_points, camera))

The coordinator (state_machine/coordinator.py) decides which arm does which task and keeps the arms out of each
other's regions; the tree's nodes are in state_machine/behaviour.py; the planning is planning/pick_planner.py.
robot None: plan only (no arm moves). camera None: the objects' known positions are used as they are.

Everything the arm does is also published as events (core/telemetry.py: the tree of each attempt and every node's
start and end, the plans, each move and the measured joints) for the live views (monitor/); a no-op when nothing
listens.
"""
import csv
import copy
import math
import time
import traceback

import numpy as np

from core import arms as arm_config
from core import telemetry
from core.arms import HOME_GRIPPER
from hardware.gripper import (GRIP_CONFIRM_READINGS, GRIP_SQUEEZE_UNITS, GRIPPER_OPEN,
                              close_gripper_with_current_feedback)
from planning.pick_planner import HOME_Q, PLAN_LOCK, PlanTimeout, miss_position, plan_task
from state_machine.coordinator import TO_HANDOFF

HARD_GRACE = 10.0   # s past args.plan_timeout before a plan that did not stop by itself is stopped

CURRENT = {"coordinator": None}  # the running coordinator (for tests and the window)
NEAR = 0.12              # another object closer than this to one with no plan may be what blocks it [m]
STRAY_RADIUS = 0.30      # after a drop, the object seen outside a bin this close to the bin or the pick: missed [m]
OTHER_OBJECT = 0.03      # a detection this close to another task's object is that object, not this one [m]
HELD_STEPS = ("lift", "to home", "raise", "turn level", "to the bin", "over box", "level jaws", "over handoff",
              "place")   # moves made holding the object


def same_object(candidates, shape, marks=None, radius=0.12):
    """Of the detections that can be `shape` (same class, colour, size), the one it is now: the nearest to where it
    was, within `radius`; farther (it was moved, or fell) only one that is not another task's object (within
    OTHER_OBJECT of a mark still to do). None when there is none."""
    old = np.asarray(shape["xyz"][:2], float)
    if not candidates:
        return None
    best = min(candidates, key=lambda o: np.linalg.norm(np.asarray(o["xyz"][:2], float) - old))
    if np.linalg.norm(np.asarray(best["xyz"][:2], float) - old) <= radius:
        return best
    others = [np.asarray(m.get("handoff_xyz") if m.get("state") == "handoff" else m["xyz"], float)[:2]
              for m in marks or [] if m.get("kind") == "shape" and m.get("state") in ("todo", "handoff", "failed")
              and m is not shape and m is not shape.get("origin") and m.get("name") == shape.get("name")]
    free = [o for o in candidates
            if all(np.linalg.norm(np.asarray(o["xyz"][:2], float) - t) > OTHER_OBJECT for t in others)]
    return min(free, key=lambda o: np.linalg.norm(np.asarray(o["xyz"][:2], float) - old)) if free else None


def follow(robot, path, gripper, send_joints=None, precise=True, step=None, **motion):
    """Move along a joint path in one smooth motion (hardware/arm.py follow_path), the gripper going to
    `gripper` on the way; precise=False: its end only roughly (faster). motion: speed / accel for this move instead
    of --speed / --accel. send_joints is not used any more. step: the plan step's name, for the live views (the
    move, and the measured joints on the way, are published: core/telemetry.py)."""
    from hardware.arm import follow_path, joints_from_observation, robot_arm

    if not telemetry.active():
        return follow_path(robot, path, gripper, precise=precise, **motion)
    arm = robot_arm(robot)
    telemetry.publish("move", arm=arm, step=step, path=[list(map(float, q)) for q in path], gripper=gripper)
    last = [0.0]

    def feedback(obs):                                     # the measured joints, about 25 times a second
        now = time.monotonic()
        if now - last[0] >= 0.04:
            last[0] = now
            q, grip = joints_from_observation(obs, arm)
            telemetry.publish("joints", arm=arm, q=q, gripper=grip)

    ok = follow_path(robot, path, gripper, precise=precise, feedback_callback=feedback, **motion)
    telemetry.publish("moved", arm=arm, step=step, ok=bool(ok))
    return ok


def go_home(robot, send_joints, read_joints_rad, gripper=None, **motion):
    """Home, the gripper at HOME_GRIPPER (config/arms.yaml home.gripper), or at `gripper`."""
    follow(robot, [read_joints_rad(robot), HOME_Q], HOME_GRIPPER if gripper is None else gripper, send_joints,
           precise=False, step="home", **motion)


def return_motion(args):
    """speed / accel for the moves back after a miss or a release (--return-speed / --return-accel); {} = as any
    other move."""
    speed = getattr(args, "return_speed", 0) or 0
    if speed <= 0:
        return {}
    return {"speed": float(speed), "accel": float(getattr(args, "return_accel", 0) or 3 * speed)}


class TaskActions:
    """The actions of one arm's behaviour tree; the blackboard bb holds this attempt's data (plans, hold, why)."""

    def __init__(self, arm, robot, coordinator, marks, last_q, args, io, handoff_points, camera, planner=None):
        self.arm, self.robot, self.coordinator, self.marks = arm, robot, coordinator, marks
        self.planner = planner                              # planning/planner_service.py ArmPlanner, or None
        self.prefetch = None                                # the next task, planned ahead while this one moves
        self.last_q, self.args, self.handoff_points, self.camera = last_q, args, handoff_points, camera
        self.send_joints, self.read_joints_rad = io
        self.home_at = time.monotonic()                     # when the arm was last home (out of the camera's view)

    def say(self, text):
        self.coordinator.set_state(self.arm, text)

    @staticmethod
    def _move(shape, xyz, pixel=None, yaw=None):
        for s in {id(shape): shape, id(shape.get("origin", shape)): shape.get("origin", shape)}.values():
            s["xyz"] = np.asarray(xyz, float)
            if pixel is not None:
                s["pixel"] = pixel
            if yaw is not None:
                s["yaw"] = yaw

    # ---- seeing
    def _look(self, find):
        """find(since) -> an answer or None, looked for up to --redetect-looks times: first in the frames since the
        arm was home (out of the view), then in newer ones (the other arm may have been in the way)."""
        looks = max(1, int(getattr(self.args, "redetect_looks", 3)))
        for i in range(looks):
            found = find(self.home_at if i == 0 else time.monotonic())
            if found is not None:
                return found
        return None

    def locate_object(self, bb):
        task = bb["task"]
        if self.camera is None:
            return True
        seen = self._look(lambda since: self.camera.find_object(task.shape, since, self.marks))
        if seen is None:                                    # never planned where it was: it may have moved or fallen
            bb["why"] = "not seen"
            return False
        xyz, pixel, yaw = (*seen, None)[:3]
        moved = np.linalg.norm(np.asarray(xyz[:2]) - np.asarray(task.shape["xyz"][:2]))
        base = arm_config.base(self.arm)
        if np.hypot(xyz[0] - base["x"], xyz[1] - base["y"]) > self.args.max_reach:
            self._move(task.shape, xyz, pixel, yaw)
            bb["why"] = f"out of reach (moved {100 * moved:.0f} cm)"
            return False
        if moved > 0.01:
            print(f"  {self.arm}: {task.shape.get('label', 'object')} is {100 * moved:.0f} cm from where it was")
        self._move(task.shape, xyz, pixel, yaw)
        return True

    def claim_regions(self, bb):
        self.coordinator.relocate(bb["task"])               # the regions of where the object and its bin are now
        if self.coordinator.claim(bb["task"]):
            return True
        bb["why"] = "region taken"                         # back to the queue, no attempt counted
        return False

    def _update_bin(self, task, seen):
        """Put the task's bin where it was seen ((xyz, yaw)); returns how far it moved [m]."""
        xyz, yaw = seen
        moved = float(np.linalg.norm(np.asarray(xyz[:2]) - np.asarray(task.box["xyz"][:2])))
        task.box["xyz"] = np.asarray(xyz, float)
        if yaw is not None:
            task.box["yaw"] = float(yaw)
        return moved

    def locate_bin(self, bb):
        task = bb["task"]
        if self.camera is None:
            return True
        seen = self._look(lambda since: self.camera.find_bin(task.box, since))
        if seen is None:                                    # not to its last known place: it may have been moved
            bb["why"] = f"{task.box['colour']} bin not seen"
            return False
        if self._update_bin(task, seen) > 0.02:
            print(f"  {self.arm}: the {task.box['colour']} bin has moved")
        return True

    def _move_bin_mark(self, old_xyz, box):
        """The planner's mark of a bin (in self.marks: what plans avoid) moved to where `box` is now: the mark of that
        colour nearest to old_xyz (a different dict from the task's bin when they come from different checks)."""
        same = [m for m in self.marks if m.get("kind") == "box" and m.get("colour") == box["colour"] and m is not box]
        if not same:
            return
        mark = min(same, key=lambda m: float(np.linalg.norm(np.asarray(m["xyz"], float)[:2]
                                                            - np.asarray(old_xyz, float)[:2])))
        if np.linalg.norm(np.asarray(mark["xyz"], float)[:2] - np.asarray(old_xyz, float)[:2]) <= 0.05:
            mark["xyz"] = np.asarray(box["xyz"], float)
            if box.get("yaw") is not None:
                mark["yaw"] = float(box["yaw"])

    def bin_still_there(self, bb, over_bin=False):
        """After the lift, before the carry: the bin looked at again (a judge may move it while the arm works). Moved
        more than --bin-moved: the way over it planned again from here, the object held. Not seen: its place from
        before the pick. over_bin (the simple tree, round 3): the arm is over the bin already, before the release;
        no way to the moved bin: carried back the way it came (carry_back), then put back down where it was."""
        task = bb["task"]
        if self.camera is None:
            return True
        seen = self.camera.find_bin(task.box, time.monotonic() - getattr(self.args, "redetect_wait", 0.6))
        if seen is None:
            return True
        old = (np.array(task.box["xyz"], float), task.box.get("yaw"))
        moved = self._update_bin(task, seen)
        if moved <= getattr(self.args, "bin_moved", 0.02):
            task.box["xyz"], task.box["yaw"] = old            # within the camera's noise: the plan stays
            return True
        self._move_bin_mark(old[0], task.box)              # the planner's obstacle moves with it
        print(f"  {self.arm}: the {task.box['colour']} bin moved {100 * moved:.0f} cm "
              + ("while it was carried there" if over_bin else "while it was being picked")
              + ": planning the way there again")
        from planning.pick_planner import plan_drop

        start_q = self.last_q[self.arm] if self.robot is None else self.read_joints_rad(self.robot)
        try:
            with PLAN_LOCK:
                drop = plan_drop(task, bb["plans"], start_q, self._obstacles(leave_out=[task.shape]), self.args)
        except RuntimeError as error:
            print(f"  {self.arm}: no plan to the moved bin ({error}): putting it back down where it was")
            if over_bin:
                self.carry_back(bb)
            self.put_back(bb)
            bb["why"] = "bin moved"
            return False
        keep = [(k, p) for k, p in bb["plans"] if k not in ("raise", "turn level", "to the bin", "over box",
                                                                 "level jaws")]
        bb["plans"] = keep + drop
        if telemetry.active():
            telemetry.publish("plan", arm=self.arm, task=task.label(),
                              plans=[(step, [list(map(float, q)) for q in path]) for step, path in bb["plans"]],
                              target=[float(v) for v in task.shape["xyz"]], grasp_z=float(bb.get("grasp_z", 0.0)),
                              goal=[float(v) for v in task.box["xyz"]])
        return True

    def bin_from_home(self, bb):
        """Round 3 (config/games/pick_and_place_simple.yaml home_before_drop): after the lift the arm goes HOME with
        the object still in the closed gripper (plan step "to home"), out of the camera's view, and looks where its
        bin is NOW from there (nothing of the arm hides the table). The drop is then planned from home to where the
        bin is (planning/pick_planner.py plan_drop), whether it moved or not. Not seen: its place as before. No way
        home with the object: the bin is checked from where the arm is (bin_still_there), as before. No way to
        the bin from home: back to where it was lifted and put down there (False, bb["why"] "bin moved")."""
        task = bb["task"]
        from planning.pick_planner import plan_carry_home, plan_drop

        start_q = self.last_q[self.arm] if self.robot is None else self.read_joints_rad(self.robot)
        try:
            with PLAN_LOCK:
                way = plan_carry_home(task, bb["plans"], start_q, self._obstacles(leave_out=[task.shape]), self.args)
        except RuntimeError as error:
            print(f"  {self.arm}: {error}: its bin is checked from here")
            return self.bin_still_there(bb)
        labels = [label for label, _ in bb["plans"]]
        at = labels.index("lift") + 1
        bb["plans"] = bb["plans"][:at] + [("to home", way)] + bb["plans"][at:]
        print(f"  {self.arm}: home with the object held, to look where its {task.box['colour']} bin is")
        if not self._follow(bb, "to home", bb["hold"]):
            return False
        self.last_q[self.arm] = list(way[-1]) if self.robot is None else self.read_joints_rad(self.robot)
        self.home_at = time.monotonic()                    # the frames from now on: the arm is out of the view
        bb["home_held"] = True
        if self.camera is not None:
            seen = self._look(lambda since: self.camera.find_bin(task.box, since))
            if seen is None:
                print(f"  {self.arm}: the {task.box['colour']} bin is not seen from home: its place as before")
            else:
                old = (np.array(task.box["xyz"], float), task.box.get("yaw"))
                moved = self._update_bin(task, seen)
                if moved <= getattr(self.args, "bin_moved", 0.02):
                    task.box["xyz"], task.box["yaw"] = old    # within the camera's noise
                else:
                    self._move_bin_mark(old[0], task.box)
                    print(f"  {self.arm}: the {task.box['colour']} bin moved {100 * moved:.0f} cm: going to where "
                          f"it is now")
        start_q = self.last_q[self.arm] if self.robot is None else self.read_joints_rad(self.robot)
        try:
            with PLAN_LOCK:
                drop = plan_drop(task, bb["plans"], start_q, self._obstacles(leave_out=[task.shape]), self.args)
        except RuntimeError as error:
            print(f"  {self.arm}: no plan from home to the bin ({error}): putting it back down where it was")
            if self._follow(bb, "to home", bb["hold"], path=list(reversed(way))):
                self.put_back(bb)
            bb["why"] = "bin moved"
            return False
        keep = [(k, p) for k, p in bb["plans"] if k not in ("raise", "turn level", "to the bin", "over box",
                                                                 "level jaws")]
        bb["plans"] = keep + drop
        if telemetry.active():
            telemetry.publish("plan", arm=self.arm, task=task.label(),
                              plans=[(step, [list(map(float, q)) for q in path]) for step, path in bb["plans"]],
                              target=[float(v) for v in task.shape["xyz"]], grasp_z=float(bb.get("grasp_z", 0.0)),
                              goal=[float(v) for v in task.box["xyz"]])
        return True

    def verify_drop(self, bb):
        """After the release, from home: the object must not be seen outside the bin (objects in a bin are left
        out of the detections); seen near the bin or where it was picked, it fell: try again from there."""
        task = bb["task"]
        if self.camera is None or self.robot is None:
            return True
        stray = self.camera.find_stray(task.shape, max(self.home_at, time.monotonic() - 0.2),
                                       near=[task.box["xyz"], bb["picked_at"]], marks=self.marks)
        if stray is None:
            return True
        print(f"  {self.arm}: it is not in the {task.box['colour']} bin (seen at x {stray[0][0]:.2f} "
              f"y {stray[0][1]:.2f})")
        self._move(task.shape, *stray)
        self.coordinator.relocate(task)
        bb["why"] = "drop missed"
        return False

    # ---- planning
    def _obstacles(self, leave_out=()):
        """What the planner avoids: the objects still on the table (columns, with --neighbour-radius), the bins, and
        the other arm at its last known joint angles. leave_out: marks that will be gone by then."""
        gone = {id(m) for m in leave_out}
        return {"shapes": [m for m in self.marks if m["kind"] == "shape" and id(m) not in gone
                           and m["state"] in ("todo", "handoff", "failed")],
                "boxes": [m for m in self.marks if m["kind"] == "box"], "arms": dict(self.last_q)}

    def _inputs(self, task, start_q, obstacles):
        """Everything a plan depends on, to tell whether a plan made ahead of time is still right."""
        return {"shape": np.array(task.shape["xyz"], float), "box": np.array(task.box["xyz"], float),
                "opening": task.shape.get("open_cmd"), "start": np.array(start_q, float),
                "boxes": [np.array(b["xyz"], float) for b in obstacles["boxes"]],
                "shapes": [np.array(m["xyz"], float) for m in obstacles["shapes"]] if self.args.neighbour_radius != 0
                else [],
                "arms": {a: np.array(q, float) for a, q in obstacles["arms"].items() if a != self.arm}}

    def _still_valid(self, planned, now):
        """Why a plan made ahead of time cannot be used now (None: it can). Positions within 2 mm, the other arm
        within 1 deg, the start pose within --prefetch-tolerance (the arm starts where the plan assumed)."""
        close = lambda a, b: np.linalg.norm(a - b) <= 0.002
        if not close(planned["shape"], now["shape"]):
            return "the object moved"
        if not close(planned["box"], now["box"]) or len(planned["boxes"]) != len(now["boxes"]) or \
                not all(close(a, b) for a, b in zip(planned["boxes"], now["boxes"])):
            return "a bin moved"
        if len(planned["shapes"]) != len(now["shapes"]) or \
                not all(close(a, b) for a, b in zip(planned["shapes"], now["shapes"])):
            return "the other objects changed"
        if planned["opening"] != now["opening"]:
            return "another gripper opening"
        if planned["arms"].keys() != now["arms"].keys() or any(
                np.abs(planned["arms"][a] - now["arms"][a]).max() > math.radians(1.0) for a in now["arms"]):
            return "the other arm is elsewhere"
        off = math.degrees(np.abs(planned["start"] - now["start"]).max())
        if off > getattr(self.args, "prefetch_tolerance", 3.0):
            return f"the arm starts {off:.1f} deg from where the plan assumed"
        return None

    def _prefetch_start(self, bb):
        """Where the next task's plan made ahead starts: the home pose (the arm goes home after each object), or with
        args.plan_ahead_from_release (the simple tree: the next object straight from the bin) where this object is
        released: the end of the plan's "level jaws" or "over box" step."""
        if getattr(self.args, "plan_ahead_from_release", False):
            plans = dict(bb.get("plans", []))
            for step in ("level jaws", "over box"):
                if step in plans:
                    return [float(v) for v in plans[step][-1]]
        return list(HOME_Q)

    def _prefetch_next(self, bb):
        """While this task's object is carried: plan the next task (from _prefetch_start) in the planner's
        process."""
        if self.planner is None or self.planner.mode != "process" or not getattr(self.args, "prefetch", True):
            return
        task = bb["task"]
        upcoming = self.coordinator.peek(self.arm, exclude=task)
        if upcoming is None:
            return
        start = self._prefetch_start(bb)
        now = self._obstacles(leave_out=[task.shape, task.shape.get("origin", task.shape)])
        now["arms"][self.arm] = list(start)
        self.prefetch = {"task": upcoming, "inputs": self._inputs(upcoming, start, now),
                         "future": self.planner.submit(upcoming, start, now, self.args)}
        print(f"  {self.arm}: planning the next object ahead ({upcoming.shape.get('label', 'object')}) while this "
              f"one is carried")

    @staticmethod
    def _keep_progress(task, error) -> bool:
        """A plan out of time (PlanTimeout): keep the grasp options it tried, for the next plan of this object
        (planning/pick_planner.py plan_task goes on after them). Whether it got further than before."""
        new = (getattr(error, "progress", None) or {}).get("tried") or {}
        old = (task.shape.get("plan_progress") or {}).get("tried") or {}
        # the objects round it changed since the last plan (its "scene"): that plan started again, a new count
        moved = (getattr(error, "progress", None) or {}).get("scene") != (task.shape.get("plan_progress")
                                                                          or {}).get("scene")
        if len(new) > len(old) or (moved and new):
            task.shape["plan_progress"] = error.progress
            return True
        return False

    def plan_first(self, task, start_q=None):
        """Before the round starts (the arms still, at home): plan `task` now, from start_q (the home pose), with
        no time limit, and keep it as the plan made ahead: plan() takes it when the arm starts on this task, if the
        table is still as it was (_still_valid). Returns (planned, the planner's printout or why not)."""
        if self.planner is None or task.kind == TO_HANDOFF:
            return False, "not planned ahead"
        start = list(HOME_Q if start_q is None else start_q)
        now = self._obstacles()
        now["arms"][self.arm] = list(start)
        args = copy.copy(self.args)
        args.plan_timeout = None                           # nobody is waiting for it: every grasp option
        try:
            future = self.planner.submit(task, start, now, args)
            _, _, log = future.result()
        except Exception as error:                          # noqa: BLE001 - no plan for this one
            return False, str(error)
        self.prefetch = {"task": task, "inputs": self._inputs(task, start, now), "future": future}
        return True, log

    def _take_prefetch(self, task, start_q, obstacles, timeout=None):
        """The plan made ahead of time for this task, if it is still right: (plans, z, log), else None. timeout [s]:
        waiting for it longer stops the planner (PlanTimeout). A plan ahead that ran out of time keeps its progress:
        the plan made now goes on from there."""
        ahead, self.prefetch = self.prefetch, None
        if ahead is None or ahead["task"] is not task:
            if ahead is not None:
                ahead["future"].cancel()
            return None
        try:
            plans, z, log = self.planner.result(ahead["future"], timeout)
        except PlanTimeout as error:
            if self._keep_progress(task, error):
                print(f"  {self.arm}: the plan made ahead ran out of time: going on from where it stopped")
            return None
        except Exception:                                   # noqa: BLE001 - no plan ahead: plan now, as always
            return None
        why = self._still_valid(ahead["inputs"], self._inputs(task, start_q, obstacles))
        if why is not None:
            print(f"  {self.arm}: the plan made ahead is not used: {why}")
            return None
        plans[0][1][0] = list(map(float, start_q))           # the path starts where the arm really is
        return plans, z, log

    def plan(self, bb):
        task, args = bb["task"], self.args
        bb["picked_at"] = np.asarray(task.shape["xyz"], float)
        if task.kind == TO_HANDOFF:
            # the simple tree chooses a free spot on the other arm's side (shape "handoff_to"); the old game a
            # fixed handoff point (config/arms.yaml handoff)
            spot = task.shape.get("handoff_to")
            hx, hy = (float(spot[0]), float(spot[1])) if spot is not None else self.handoff_points[task.slot]
            bb["handoff_xyz"] = np.array([hx, hy, task.shape["xyz"][2]])   # same top height: it stands on the table
        obstacles = self._obstacles()
        start_q = self.last_q[self.arm] if self.robot is None else self.read_joints_rad(self.robot)
        started = time.monotonic()
        # args.plan_timeout [s] (the simple tree): the planner stops by itself after that long and gives back the
        # grasp options it tried (PlanTimeout.progress, kept in task.shape["plan_progress"]): the next plan of this
        # object goes on from there. Waiting HARD_GRACE longer than that stops the planner process (lost progress).
        limit = getattr(args, "plan_timeout", None) or None
        hard = None if limit is None else limit + HARD_GRACE
        try:
            ahead = self._take_prefetch(task, start_q, obstacles, hard)
            if ahead is not None:
                bb["plans"], z, log = ahead
                print(log, end="")
                print(f"  {self.arm}: planned ahead (before the start, or while the last object was carried)")
            elif self.planner is not None:
                bb["plans"], z, log = self.planner.plan(task, start_q, obstacles, args, bb.get("handoff_xyz"),
                                                        timeout=hard)
                print(log, end="")
            else:
                with PLAN_LOCK:
                    bb["plans"], z = plan_task(task, start_q, obstacles, args, bb.get("handoff_xyz"))
        except RuntimeError as error:
            print(getattr(error, "log", ""), end="")       # the planner's printout up to the failure
            bb["timeout"] = isinstance(error, PlanTimeout)
            bb["progress"] = bb["timeout"] and self._keep_progress(task, error)
            tried = len((task.shape.get("plan_progress") or {}).get("tried") or {})
            bb["why"] = (f"no plan within {limit:.0f} s: given up ({tried} grasp option(s) tried so far; the next plan "
                         f"goes on from there)" if bb["timeout"] else f"no plan: {error}")
            return False
        bb["grasp_z"] = z
        if telemetry.active():
            goal = bb.get("handoff_xyz") if task.kind == TO_HANDOFF else task.box["xyz"]
            telemetry.publish("plan", arm=self.arm, task=task.label(),
                              plans=[(step, [list(map(float, q)) for q in path]) for step, path in bb["plans"]],
                              target=[float(v) for v in task.shape["xyz"]], grasp_z=float(z),
                              goal=None if goal is None else [float(v) for v in goal])
        print(f"  {self.arm}: grasp at {100 * z:.1f} cm above the table "
              f"({time.monotonic() - started:.1f} s waiting for the plan)")
        return True

    def _check_grasp(self, bb, reached_q, grasped, current_ma):
        """Where the grasp point really went (forward kinematics of the joint readings) against the plan and the
        object: printed, and a row in outputs/grasp_log.csv. Separates the errors: planned vs object = the planner's
        tolerance; reached vs planned = the motors not reaching the planned joint angles. When both are small but
        grasps still miss, the error is outside the model: the camera's position of the object, or the arm's
        calibration (the model's joint angles are not the real ones), or bending the encoders do not see."""
        try:
            from core.arms import arm_from_table
            from core.paths import OUTPUTS
            from planning.kinematics import grasp_pose, reach_frame

            task = bb["task"]
            planned_q = dict(bb["plans"])["grasp"][-1]
            target = (arm_from_table(self.arm) @ np.append(task.shape["xyz"], 1.0))[:3]
            target[2] = bb.get("grasp_z", target[2])
            planned, tilt = grasp_pose(planned_q)
            reached, _ = grasp_pose(reached_q)
            along, across = reach_frame(target)
            parts = lambda v: (1000 * float((v - target)[:2] @ along), 1000 * float((v - target)[:2] @ across),
                               1000 * float((v - target)[2]))
            p_off, r_off = parts(planned), parts(reached)
            joints = np.degrees(np.asarray(reached_q, float) - np.asarray(planned_q, float))
            posture = "top-down" if tilt < 45 else "level"
            text = lambda o: f"{o[0]:+.0f} along, {o[1]:+.0f} across, {o[2]:+.0f} z"
            print(f"  {self.arm}: grasp check ({posture}, {100 * np.linalg.norm(target[:2]):.0f} cm out), mm from the "
                  f"object (along: + beyond, - short; across: + left): planned {text(p_off)} | reached {text(r_off)} | "
                  f"joints off " + " ".join(f"{d:+.1f}" for d in joints) + " deg")
            path = OUTPUTS / "grasp_log.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            new = not path.is_file()
            with path.open("a", newline="") as handle:
                out = csv.writer(handle)
                if new:
                    out.writerow(["time", "arm", "object", "posture", "reach_cm", "target_x", "target_y", "target_z",
                                  "planned_along_mm", "planned_across_mm", "planned_z_mm", "reached_along_mm",
                                  "reached_across_mm", "reached_z_mm", "pan_deg", "lift_deg", "elbow_deg",
                                  "wrist_flex_deg", "wrist_roll_deg", "grasped", "current_ma"])
                out.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), self.arm, task.shape.get("label", ""), posture,
                              round(100 * float(np.linalg.norm(target[:2])), 1), *np.round(target, 4),
                              *np.round(p_off, 1), *np.round(r_off, 1), *np.round(joints, 2), int(bool(grasped)),
                              round(float(current_ma), 1)])
        except Exception as error:                          # noqa: BLE001 - a check must never stop the arm
            print(f"  {self.arm}: grasp check failed ({error})")

    # ---- moving (each one is a no-op without a robot: plan only)
    # where the gripper is put somewhere ("turn level": the wrist must have turned before the arm goes on to the
    # bin); the rest only roughly
    PRECISE_STEPS = ("grasp", "over box", "level jaws", "turn level", "place")

    def _follow(self, bb, step, gripper, path=None):
        """Follow the plan's step (or `path`). True when the arm arrived, or ended within --arrive-tol degrees of
        it (a held object's weight, a light touch); else False with bb["why"], and bb["halt"] when the object is
        held (the arm then stays where it is: nothing is released somewhere unplanned)."""
        if self.robot is None:
            return True
        path = dict(bb["plans"])[step] if path is None else path
        # holding the object the gripper is told to squeeze past where the object stops it (close_gripper_with_
        # current_feedback hold): it never gets there, so a held move does not wait for it (it waited out the
        # 3 s settle timeout of every precise step: "over box", "level jaws")
        held = {"gripper_tolerance": float("inf")} if step in HELD_STEPS and not bb.get("released") else {}
        precise = step in self.PRECISE_STEPS or (step == "above shape" and "tower_support" in bb["task"].shape)
        if follow(self.robot, path, gripper, self.send_joints, precise=precise, step=step, **held):
            return True
        tol = float(getattr(self.args, "arrive_tol", 5.0))
        if held and self._off(path[-1]) > tol:
            # holding the object and short of the goal (its weight, a neighbour dragged along): once more, from
            # where the arm is, before anything is given up (an arm that stops is lost for the rest of the round)
            print(f"  {self.arm}: '{step}' ended {self._off(path[-1]):.1f} deg from its goal: trying the rest of it "
                  f"again")
            if follow(self.robot, [self.read_joints_rad(self.robot), list(path[-1])], gripper, self.send_joints,
                      precise=step in self.PRECISE_STEPS, step=step, **held):
                return True
        return self._arrived(bb, step, path[-1])

    def _off(self, goal):
        """How far the arm is from a joint pose: the largest joint difference [deg]."""
        return float(np.degrees(np.max(np.abs(np.asarray(self.read_joints_rad(self.robot)) - np.asarray(goal)))))

    def _arrived(self, bb, step, goal):
        off = float(np.degrees(np.max(np.abs(np.asarray(self.read_joints_rad(self.robot)) - np.asarray(goal)))))
        tol = float(getattr(self.args, "arrive_tol", 5.0))
        if off <= tol:
            print(f"  {self.arm}: '{step}' ended {off:.1f} deg from its goal (within {tol:.0f}): carrying on")
            return True
        print(f"  {self.arm}: '{step}' did not arrive ({off:.1f} deg from its goal)")
        bb["why"] = f"move did not arrive ({step})"
        if step == "lift" and not bb.get("released") and "plans" in bb:
            # still over the place it was picked from: back down, let go of it there and carry on (home, a new
            # check of the table finds it again), instead of standing still for the rest of the round
            print(f"  {self.arm}: the lift did not get there with the object: putting it back down and letting go")
            down = dict(bb["plans"])["lift"][0]
            follow(self.robot, [self.read_joints_rad(self.robot), list(down)], bb.get("hold"), self.send_joints,
                   precise=False, step="lift", gripper_tolerance=float("inf"))
            self.send_joints(self.robot, self.read_joints_rad(self.robot), gripper=bb.get("opening", GRIPPER_OPEN))
            time.sleep(max(0.0, getattr(self.args, "release_pause", 0.2)))
            bb["released"] = True
            bb["why"] = "the lift did not arrive: put back down"
            return False
        if step in HELD_STEPS and not bb.get("released"):
            bb["halt"] = True
        return False

    def grasp(self, bb):
        task = bb["task"]
        bb["opening"] = task.shape.get("open_cmd", GRIPPER_OPEN)     # as wide as this shape needs
        try:                    # a level grasp may open wider (config/grasping.yaml level_open_extra_mm), as planned
            from planning.kinematics import grasp_pose
            from planning.pick_planner import grasp_settings, opening_for_posture

            _, tilt = grasp_pose(dict(bb["plans"])["grasp"][-1])
            bb["opening"] = opening_for_posture(self.arm, grasp_settings(task.shape.get("name"), task.shape.get("size")),
                                                bb["opening"], "level" if tilt >= 45 else "down",
                                                extra_side_mm=task.shape.get("side_opening_extra_mm", 0.0))
        except Exception as error:                              # noqa: BLE001 - keep the object's opening
            print(f"  {self.arm}: the level opening was not worked out ({error}); the object's opening")
        if self.robot is None:
            bb["hold"] = bb["opening"]
            return True
        if not self._follow(bb, "above shape", bb["opening"]):
            return False
        if "tower_support" in task.shape:
            opening = float(self.robot.get_observation()["gripper.pos"])
            if not np.isfinite(opening) or opening < bb["opening"] - 2.:
                bb["why"] = f"jaws not open above cube ({opening:.1f}/{bb['opening']:.1f})"
                return False
        if not self._follow(bb, "grasp", bb["opening"]):
            return False
        reached_q = self.read_joints_rad(self.robot)
        bb["measured_grasp_q"] = list(reached_q)
        telemetry.publish("joints", arm=self.arm, q=list(map(float, reached_q)), gripper=bb["opening"])
        trace, info = [], {}
        from planning.pick_planner import grasp_settings

        squeeze = float(grasp_settings(task.shape.get("name"), task.shape.get("size")).get("squeeze", GRIP_SQUEEZE_UNITS))
        squeeze += float(getattr(self.args, "squeeze_extra", 0.0) or 0.0)   # the simple game holds firmer
        grasped, stop, hold, current_ma = close_gripper_with_current_feedback(
            self.robot, 0.0, self.args.grip_current_ma,
            int(getattr(self.args, "grip_confirm_readings", None) or GRIP_CONFIRM_READINGS), squeeze,
            miss_below=miss_position(task.shape, self.args),
            stall_readings=getattr(self.args, "grip_stall_readings", 5) or None,
            empty_below=getattr(self.args, "grip_empty", 8.0), trace=trace, info=info,
            close_speed=getattr(self.args, "grip_close_speed", 40.0) or None)
        self._check_grasp(bb, reached_q, grasped, current_ma)
        self._log_gripper(task, bb["opening"], trace, info.get("reason", ""), grasped)
        if not grasped:
            print(f"  {self.arm}: missed it (gripper {info.get('reason', '')} at {stop:.0f}/100, {current_ma:.0f} mA, "
                  f"peak {max((c for _, _, c in trace), default=0):.0f} mA)")
            bb["why"] = f"gripper {info.get('reason', 'missed')} at {stop:.0f}/100, {current_ma:.0f} mA"   # the views
            return False
        print(f"  {self.arm}: holding it ({info.get('reason', '')}: stopped at {stop:.0f}/100, {current_ma:.0f} mA)")
        bb["hold"] = hold
        bb["empty_below"] = miss_position(task.shape, self.args)    # the jaws closed past this: nothing between
        return True

    def _log_gripper(self, task, opening, trace, reason, grasped):
        """Every reading of this close (time, gripper position, current) as rows of outputs/gripper_trace.csv, to see
        how the real gripper behaves on each object (where it stops, how high the current gets)."""
        try:
            from core.paths import OUTPUTS

            path = OUTPUTS / "gripper_trace.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            new = not path.is_file()
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            with path.open("a", newline="") as handle:
                out = csv.writer(handle)
                if new:
                    out.writerow(["time", "arm", "object", "opened_to", "result", "grasped", "t_s", "position",
                                  "current_ma"])
                for t, position, current in trace:
                    out.writerow([stamp, self.arm, task.shape.get("label", ""), round(float(opening), 1), reason,
                                  int(bool(grasped)), t, position, current])
        except Exception as error:                          # noqa: BLE001 - logging must never stop the arm
            print(f"  {self.arm}: gripper trace not saved ({error})")

    def back_off(self, bb):
        bb["missed"] = True                                  # the way back is quick (--return-speed)
        if self.robot is not None:
            follow(self.robot, dict(bb["plans"])["lift"], bb["opening"], self.send_joints, precise=False,
                   step="back off", **return_motion(self.args))
        return True

    def lift(self, bb):
        self._prefetch_next(bb)                             # plan the next object while this one is carried
        return self._follow(bb, "lift", bb["hold"])

    def still_holding(self, bb):
        """The gripper's position: closed past where the object would stop it (miss_position), it is not in the
        jaws any more (it slipped out on the way): bb["lost"], then home and the task again."""
        if self.robot is None or bb.get("empty_below") is None:
            return True
        try:
            position = float(self.robot.get_observation()["gripper.pos"])
        except Exception:                                   # noqa: BLE001 - no reading: carry on as planned
            return True
        if position >= float(bb["empty_below"]):
            return True
        print(f"  {self.arm}: the gripper closed to {position:.0f}/100 (below {bb['empty_below']:.0f}): "
              f"it is not holding the object any more")
        bb["why"], bb["lost"] = "dropped while carried", True
        return False

    def carry_back(self, bb):
        """Over the bin (holding the object, before the release): back the way it came, to the end of the lift (each
        carry step after "lift" up to "over box", reversed), for put_back."""
        labels = [label for label, _ in bb["plans"]]
        if "over box" not in labels:
            return True
        start = labels.index("lift") + 1 if "lift" in labels else 0
        steps = dict(bb["plans"])
        for label in reversed(labels[start:labels.index("over box") + 1]):
            if not self._follow(bb, label, bb["hold"], path=list(reversed(steps[label]))):
                return False
        return True

    def put_back(self, bb):
        """Holding the object after the lift: back down the lift, open, up again, home (no bin to take it to)."""
        if self.robot is None:
            return
        lift = dict(bb["plans"])["lift"]
        if self._follow(bb, "lift", bb["hold"], path=list(reversed(lift))):
            self.send_joints(self.robot, lift[0], gripper=bb.get("opening", GRIPPER_OPEN))
            time.sleep(max(0.0, getattr(self.args, "release_pause", 0.2)))
            bb["released"] = True
            self._follow(bb, "lift", bb.get("opening", GRIPPER_OPEN))
            self.home(bb)

    def carry_to_bin(self, bb):
        # every step after "lift" up to "over box" in the plan's order: with no room to turn the wrist over the bin,
        # the planner puts the turn before it ("raise", "turn level", "to the bin": planning/pick_planner.py
        # with_level_jaws), so the jaws arrive level
        labels = [label for label, _ in bb["plans"]]
        start = labels.index("lift") + 1 if "lift" in labels else 0
        if bb.get("home_held") and "to home" in labels:    # it is home already (bin_from_home): from there
            start = labels.index("to home") + 1
        bb["release_at"] = "over box"
        for label in labels[start:labels.index("over box") + 1]:
            if not self._follow(bb, label, bb["hold"]):
                return False
        return True

    def jaws_level(self, bb):
        """Whether the jaws are already as at the start over the bin (planning/pick_planner.py jaws_level), or the
        plan has no turn for them (config/grasping.yaml level_jaws_at_drop: false)."""
        from planning.pick_planner import grasp_settings, jaws_level

        plans = dict(bb["plans"])
        if "level jaws" in plans:
            return False
        if not grasp_settings(bb["task"].shape.get("name"), bb["task"].shape.get("size")).get("level_jaws_at_drop", True):
            return True
        return jaws_level(plans["over box"][-1])

    def level_jaws(self, bb):
        """Turn only the wrist so the jaws are as at the start (the plan's "level jaws" step), then release there.
        The planner always gives a plan with the jaws level at the release (planning/pick_planner.py
        with_level_jaws), so a plan without it is never released: this fails and the object stays held."""
        if "level jaws" not in dict(bb["plans"]):
            print(f"  {self.arm}: the plan has no turn to level the jaws over the bin: NOT released (held)")
            return False
        if not self._follow(bb, "level jaws", bb["hold"]):
            return False
        bb["release_at"] = "level jaws"
        return True

    def place_on_dropoff(self, bb):
        bb["release_at"] = "place"
        return self._follow(bb, "over handoff", bb["hold"]) and self._follow(bb, "place", bb["hold"])

    def verify_dropoff(self, bb):
        """From home: where the object really stands on the drop-off (it may have tipped or slid), and its angle,
        for the other arm's task (coordinator.finish). Not seen: the other arm looks for it itself."""
        task = bb["task"]
        if self.camera is None or self.robot is None:
            return True
        probe = dict(task.shape, xyz=np.asarray(bb["handoff_xyz"], float), origin=task.shape.get("origin",
                                                                                                    task.shape))
        seen = self._look(lambda since: self.camera.find_object(probe, since, self.marks))
        if seen is None:
            print(f"  {self.arm}: not seen on the drop-off: {task.then_arm} will look for it")
            return True
        xyz, _, yaw = (*seen, None)[:3]
        off = float(np.linalg.norm(np.asarray(xyz[:2]) - np.asarray(bb["handoff_xyz"][:2])))
        if off > 0.01:
            print(f"  {self.arm}: it stands {100 * off:.0f} cm from the drop-off point")
        bb["handoff_xyz"] = np.array([xyz[0], xyz[1], bb["handoff_xyz"][2]])
        bb["handoff_yaw"] = yaw
        return True

    def release(self, bb):
        if self.robot is not None:
            # open only as wide as it was picked with: a wide-open jaw swings into the object just put down
            telemetry.publish("move", arm=self.arm, step="release", path=[dict(bb["plans"])[bb["release_at"]][-1]],
                              gripper=bb.get("opening", GRIPPER_OPEN))
            self.send_joints(self.robot, dict(bb["plans"])[bb["release_at"]][-1],
                             gripper=bb.get("opening", GRIPPER_OPEN))
            time.sleep(max(0.0, getattr(self.args, "release_pause", 0.2)))   # let it fall clear of the jaws
            telemetry.publish("moved", arm=self.arm, step="release", ok=True)
        bb["released"] = True                                # the way back is quick (--return-speed)
        return True

    def leave_dropoff(self, bb):
        self._follow(bb, "leave handoff", bb.get("opening", GRIPPER_OPEN))   # let go already: home either way
        return True

    def sweep(self, lines, *, planner=None, obstacles=None, on_plan=None):
        """Push the CLOSED gripper through a pile along the first of `lines` [(start xy, end xy)] (TABLE) that has a
        plan (planning/sweep.py, planning/pick_planner.py plan_sweep): over its start, down, along it slowly, up.
        The objects are pushed apart; the arm's next check of the table finds them where they are then. True when
        it swept."""
        planner = self.planner if planner is None else planner
        if planner is None or not lines:
            return False
        start_q = self.last_q[self.arm] if self.robot is None else self.read_joints_rad(self.robot)
        obstacles = self._obstacles() if obstacles is None else dict(obstacles)
        obstacles["shapes"] = []                           # what is pushed is not in the way
        try:
            plans, log = planner.sweep(start_q, obstacles, self.args, lines)
        except Exception as error:                          # noqa: BLE001 - no sweep: the round goes on
            print(f"  {self.arm}: no sweep ({error})")
            return False
        print(log, end="")
        if on_plan is not None and on_plan(plans) is False:
            return False
        settings = getattr(self.args, "sweep", None) or {}
        slow = {"speed": float(settings.get("speed", 25.0)), "accel": float(settings.get("accel", 60.0))}
        closed = float(settings.get("gripper", 2.0))
        if self.robot is not None:
            for label, path in plans:
                motion = slow if label in ("sweep down", "sweep") else {}
                if not follow(self.robot, path, closed, self.send_joints, precise=False, step=label,
                              gripper_tolerance=float("inf"), **motion):
                    off = float(np.degrees(np.max(np.abs(np.asarray(self.read_joints_rad(self.robot))
                                                         - np.asarray(path[-1])))))
                    if off > float(getattr(self.args, "arrive_tol", 5.0)) and label != "sweep":
                        print(f"  {self.arm}: the sweep's '{label}' did not arrive ({off:.1f} deg off): stopped")
                        break
            self.last_q[self.arm] = self.read_joints_rad(self.robot)
        else:
            self.last_q[self.arm] = list(plans[-1][1][-1])
        return True

    def home(self, bb):
        if self.robot is not None:
            quick = return_motion(self.args) if (bb.get("missed") or bb.get("released")) else {}
            go_home(self.robot, self.send_joints, self.read_joints_rad, getattr(self, "home_gripper", None), **quick)
            self.last_q[self.arm] = self.read_joints_rad(self.robot)
        self.home_at = time.monotonic()
        return True
