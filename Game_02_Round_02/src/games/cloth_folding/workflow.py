"""The whole cloth-folding round, one deterministic plan with a few looks: drag the cloth into the folding zone, fold
it in half with both arms, drag it a quarter turn, fold it in half again, drag it to its place.

    python run_game.py cloth_folding workflow                 # THE REAL ARMS + the ZED (windows: camera, current)
    python run_game.py cloth_folding sim                               # the same code on the simulated arms, camera, cloth

Before every cloth the folding zone is checked (run_cloths, zone_occupant; not with --only):
  - a 150 x 150 (quarter, folded) cloth in it is pushed into a corner first (park), then the zone is checked again;
  - a 300 x 150 (half) cloth in it is finished in rectangle mode: turn, fold2, park (a half found elsewhere too);
  - free (or a flat cloth in it): the steps below.

The steps (each looks at the cloth first; the arms are left out of the picture at their joint angles):

  1. zone    drag the flat cloth into the folding zone: centred between the arms (zone.y), its near edge at
             zone.near_x (just inside the tape's near side), its edges along the tape. One arm presses its closed
             fingertip onto the cloth (down in drag.touch_step steps until its motors' current rises by
             fold_half.contact_ma: the table), comes up drag.hover (1 mm), drags it along a bow, lifts. Where it
             presses and which way it bows: drag.py (the tow model); drags until close enough (drag.max_drags, 0: no limit), looking after each.
  2. fold1   fold it in half towards the far side: each arm takes the near corner on its side. The wrist turns (near
             its roll limit) so the jaws close along the cloth's side edge: the fixed finger lands on the corner
             (fold.inset inside it) and the open moving jaw lies outside the cloth on the near side, towards the
             arm's base; pressed onto the table (current), both grippers close together (current: the cloth
             pinched). Both corners go up a skewed bell (fold1.arch_height, peak at fold1.arch_peak of the way,
             later than the middle) to the far corners; both arms stop at the peak, the camera looks again and the
             far corners seen become the targets; the rest of the arch is planned again, ends fold1.place_above over
             the targets and comes straight down until the current says the table; the grippers open slowly
             together; lift, home. A look checks the cloth is now about 300 x 150 (half).
  3. turn    drag the half-folded cloth a quarter turn: its long side pointing away from the arms, its near edge at
             zone.near_x (as 1, the tow model finds the press point and the bow, e.g. reaching over to its far side
             and bowing towards the middle).
  4. fold2   as 2 with the two near corners of the narrow side (150 mm apart) to the far ones, but (fold2.path
             "lift", found best by teleop) straight up over the grip to ~15-18 cm (fold2.lift_height, as high as
             the arm reaches), a look there, then a straight line down onto the far corners. A look checks a quarter (150 x 150).
  5. place   drag the folded cloth into a corner inside the tape (park: the spots in turn, nearest park.corner first).

No recovery: each look reports what it found (in the log and the window); a step that cannot be planned (out of
reach) stops the run before anything moves for it, and a fold that does not leave the cloth folded as wanted
(half / quarter) stops the round. --stop-after <step> ends after that step.
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from games.cloth_folding.drag import (angle_error, close_enough, deeper, plan_drag, pose_from_corners,
                                      target_pose)
from games.cloth_folding.fold_half import (ArmIK, arch, choose_corners, cloth_xy, contact_height, outline_corners,
                                           pick_cloth, segment_all,
                                           retarget, second_half, send_pose)

PHASES = ("zone", "fold1", "turn", "fold2", "place")
TOUCH_MOTORS = ("shoulder_lift", "elbow_flex", "wrist_flex")


# ---------------------------------------------------------------------------------------------- the run
class StopRequested(Exception):
    """q was pressed in the camera window: the arms stop where they are and go home."""


class Run:
    """What the steps share: the arms (real or simulated), their IK, the views (camera, current), the log."""

    def __init__(self, robots, s, views, log=print, out_dir=None):
        from hardware.arm import read_joints_rad

        self.robots, self.s, self.views, self.log = robots, s, views, log
        self.out_dir = out_dir                # outputs/cloth_folding/<time>/: run.log, the looks, touch.csv
        self.looks = 0
        self.last_result = None
        self.target_xy = None                 # the cloth being worked on: where it was last seen (TABLE xy)
        self.colour = None                    # ... and its colour, when it is one of colours.known: followed by it
        from perception.cloth.detect import known_colours

        self.known = {n for n, _ in known_colours(s)}
        self.parked = []                      # where the folded cloths were parked (TABLE xy): not taken again
        self.park_only = False                # --only place: the cloth to take is one folded before (a quarter)
        self.skipped = []                     # where cloths that could not be done were left (TABLE xy): not taken
        self.cloth_no = 0
        self.shared, self.lock = views.shared, views.lock
        self.currents = views.currents
        self.iks = {arm: ArmIK(arm, s) for arm in robots}
        self.read_q = read_joints_rad
        self.results = []                     # (step, what the look after it found)
        self.stop = getattr(views, "stop_event", None) or threading.Event()     # set by q in the camera window
        self.homing = False                   # going home after a stop: moves are allowed again
        self.seen = None                      # the cloth as last looked at, while nothing has touched it since
        self.seen_view = None                 # ... and the tape's view (picture <-> table) of that look

    def follow(self, xy, colour=None):
        """Work on the cloth at xy (TABLE [m]; None: the next look picks one) of this colour (None: any)."""
        self.target_xy = None if xy is None else np.asarray(xy, float).copy()
        self.colour = colour if colour in self.known else None
        self.seen = None

    def check(self):
        """Raise StopRequested when q was pressed (checked before and during every move)."""
        if self.stop.is_set() and not self.homing:
            raise StopRequested()

    def step(self, arm, text):
        with self.lock:
            self.shared["step"][arm] = text
        self.log(f"  {arm}: {text}")

    def phase(self, text):
        with self.lock:
            self.shared["phase"] = text
        self.log(text)

    def moved(self, arm, q, grip=None):
        with self.lock:
            old = self.shared["joints"].get(arm, (list(q), 40.0))
            self.shared.setdefault("moved_at", {})[arm] = time.monotonic()    # (ArmView.since: is a picture still good)
            self.shared["joints"][arm] = (list(q), old[1] if grip is None else float(grip))

    def feedback(self, arm):
        from hardware.arm import joints_from_observation

        def callback(obs):
            q, grip = joints_from_observation(obs, arm)
            self.moved(arm, q, grip)
            self.check()                      # q: the move stops here (the arm holds where it is)
        return callback

    def middle(self):
        """Where the next cloth is chosen from: the folding zone's middle (TABLE xy)."""
        z = self.s["zone"]
        return np.array([float(z["near_x"]) + float(self.s["cloth"]["side"]) / 2, float(z["y"])])

    def look(self, why, wait=15.0, since=None):
        """The cloth in a look taken after now (the arms left out at their joints): the one being worked on (the
        nearest to where it was last seen), or to start a cloth (self.target_xy None) the one nearest the zone's
        middle that is not folded or parked yet. Several cloths can lie on the table.
        since: a picture taken at or after this time will do (fast_fold.ArmView.since: the arm has not moved since
        the picture its last look used, so that same picture still shows its cloths as they lie)."""
        started = time.monotonic()
        asked = started if since is None else float(since) - 1e-6
        apart_until = None                    # not seen apart: look again until then before giving up
        while time.monotonic() - started < wait:
            self.check()
            res, taken, _, _ = self.views.looker.latest()
            if res is not None and taken is not None and taken > asked and res.cloths:
                starting = self.target_xy is None
                follow_on = {} if starting else {     # known by its colour: no jump limit (a big pull moves it far)
                    "max_jump": None if self.colour else float(self.s["park"]["track_jump"]),
                    # known by its colour: no size limit either (two touching cloths are split by colour; held up
                    # at a fold's peak the cloth's outline is bigger than a cloth: it was dropped and the fold went
                    # to the far corners of before the lift, past the cloth)
                    "max_size": None if self.colour else
                    float(self.s["drag"]["merged_factor"]) * float(self.s["cloth"]["side"])}
                try:
                    cloth = pick_cloth(res, self.s, near=self.middle() if starting else self.target_xy,
                                       colour=None if starting else self.colour,
                                       exclude=[*self.parked, *self.skipped],
                                       exclude_radius=float(self.s["park"]["exclude_radius"]),
                                       skip_folded=starting and not self.park_only,
                                       only_folded=starting and self.park_only, **follow_on)
                except RuntimeError as error:
                    if starting or "not seen apart" not in str(error):
                        raise
                    now = time.monotonic()
                    if apart_until is None:
                        apart_until = now + float(self.s["park"]["apart_wait"])
                        self.log(f"  look ({why}): {error}: looking again")
                    if now < apart_until:
                        asked = now                   # a newer picture
                        time.sleep(0.1)
                        continue
                    self.log(f"  look ({why}): {error}")
                    raise
                self.target_xy = cloth_xy(cloth)
                self.colour = cloth.colour if cloth.colour in self.known else None     # followed by it from now on
                self.seen_view = res.view                # the picture <-> table mapping this cloth was seen with
                self.last_result = res
                self.fresh = taken                       # when the picture of this look was taken
                others = len(res.cloths) - 1
                self.log(f"  look ({why}): {cloth.colour} {cloth.state} {cloth.size_mm[0]:.0f} x {cloth.size_mm[1]:.0f}"
                         f" mm at ({self.target_xy[0]:.3f}, {self.target_xy[1]:.3f})"
                         + (", outline by SAM" if getattr(cloth, "outline_by", "") == "sam" else "")
                         + (f"; {others} other cloth(s) on the table" if others else ""))
                self.seen = cloth
                self.save_look(why, cloth)
                return cloth
            time.sleep(0.05)
        raise RuntimeError(f"no cloth seen within {wait:.0f} s ({why})")

    def save_look(self, why, cloth, targets=None):
        """The look's top view to out_dir/look_NN_<why>.png: the mask, the fitted corners (view.py), the segmented
        outline's corners (cyan) and, at the peak, the far corners chosen (magenta). For debugging a run."""
        if self.out_dir is None or self.last_result is None or self.last_result.view is None:
            return
        try:
            import re

            import cv2

            from games.cloth_folding.view import draw_top

            view = self.last_result.view
            img = draw_top(self.last_result)
            X, Y = view.size

            def table_px(xy):                    # TABLE [m] -> the top view's pixels (tape.py mm_to_table inverted)
                mm = [(xy[1] - view.centre_table[1]) * 1000.0 + X / 2, (xy[0] - view.centre_table[0]) * 1000.0 + Y / 2]
                return tuple(int(v) for v in np.rint(view.to_px(mm)))

            for c in outline_corners(cloth, view):
                cv2.circle(img, table_px(c), 7, (255, 255, 0), 2, cv2.LINE_AA)
            for arm, t in (targets or {}).items():
                cv2.drawMarker(img, table_px(t), (255, 0, 255), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
                cv2.putText(img, arm.replace("follower_", ""), table_px(t), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 0, 255), 1, cv2.LINE_AA)
            self.looks += 1
            tag = re.sub(r"[^a-z0-9]+", "_", why.lower()).strip("_")[:40]
            cv2.imwrite(str(self.out_dir / f"look_{self.looks:02d}_{tag}.png"), img)
        except Exception as error:               # noqa: BLE001  (a picture never stops the run)
            self.log(f"  (look picture not saved: {error})")

    def touch_row(self, row):
        """One touch step to out_dir/touch.csv (the currents and how far the arm is from where it was sent)."""
        if self.out_dir is None:
            return
        import csv

        path = self.out_dir / "touch.csv"
        new = not path.exists()
        with open(path, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["time", "arm", "label", "step", "cmd_z_mm", "real_z_mm", "lag_mm",
                            *[f"{m}_rise_ma" for m in TOUCH_MOTORS], "contact"])
            w.writerow(row)

    def touched(self):
        """An arm is about to touch the cloth: what was seen of it may no longer hold."""
        self.seen = None

    def static_cloth(self, why):
        """The cloth as first seen since it was last touched (it lies still: the corners do not change, and a
        second look cannot make them worse); a look when it has been touched since."""
        if self.seen is not None:
            c = self.seen
            self.log(f"  ({why}: the cloth as first seen, untouched since: {c.colour} {c.state} "
                     f"{c.size_mm[0]:.0f} x {c.size_mm[1]:.0f} mm)")
            return c
        return self.look(why)

    def show_target(self, pose):
        with self.lock:
            self.shared["target_outline"] = None if pose is None else pose.corners()

    def arm_over(self, cloth):
        """The arm over this cloth in the last look (part of the cloth hidden under it, its outline guessed there),
        or None: the cloth's top-view mask grown by drag.under_arm_grow touching more than drag.under_arm_mm2 of
        the pixels the arms hide. Which arm: the side (TABLE y) of those pixels."""
        import cv2

        res, d = self.last_result, self.s["drag"]
        mask = getattr(cloth, "mask", None)
        if res is None or res.hidden is None or mask is None or res.view is None or mask.shape != res.hidden.shape:
            return None
        ppm = float(self.s["view"]["px_per_mm"])
        grow = max(1, int(round(float(d["under_arm_grow"]) * 1000.0 * ppm)))
        near = cv2.dilate(mask.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) > 0
        over = near & res.hidden
        if over.sum() < float(d["under_arm_mm2"]) * ppm * ppm:
            return None
        ys, xs = np.nonzero(over)
        xy = res.view.mm_to_table(res.view.to_mm(np.array([[xs.mean(), ys.mean()]])))[0]
        return "follower_pink" if xy[1] >= 0 else "follower_blue"

    def at_home(self, arm, tol_deg=8.0):
        """Whether the arm is at (near) the home pose."""
        from hardware.arm import HOME_Q

        q = np.asarray(self.read_q(self.robots[arm]), float)
        return bool(np.max(np.abs(np.degrees(q[:5] - np.asarray(HOME_Q, float)[:5]))) <= tol_deg)

    def close(self):
        for ik in self.iks.values():
            ik.close()


def follow(run, arm, path, gripper=None, speed=None, precise=True):
    from hardware.arm import follow_path

    run.check()
    robot = run.robots[arm]
    m = run.s.get("motion", {})
    if speed is None:                                # a travel move (no cloth in hand): the quick speed
        motion = {k: float(m[v]) for k, v in (("speed", "travel_speed"), ("accel", "travel_accel"),
                                              ("max_lag", "travel_max_lag")) if v in m}
    else:
        motion = {"speed": float(speed), **({"accel": float(m["accel"])} if "accel" in m else {})}
    ok = follow_path(robot, [run.read_q(robot), *path], gripper, feedback_callback=run.feedback(arm),
                     precise=precise, **motion)
    if not ok and path:
        # not arrived. Short of the end is what False has always meant, and the steps after it allow for it (a held
        # edge put down as far out as the arm reaches ends 10-15 deg short on purpose: 2026-11-25, stopping there
        # dropped pink's half in mid air). Only FAR from the end (the move hardly happened) it goes on along the
        # same path once more, from the waypoint nearest where the arm is; it never fails the step by itself
        left = float(np.max(np.abs(np.degrees(np.asarray(run.read_q(robot), float)[:5]
                                              - np.asarray(path[-1], float)[:5]))))
        if left > FAR_DEG:
            run.log(f"  {arm}: {left:.0f} deg short of the pose: once more")
            run.check()
            here = np.asarray(run.read_q(robot), float)[:5]
            nearest = int(np.argmin([float(np.max(np.abs(np.asarray(q, float)[:5] - here))) for q in path]))
            ok = follow_path(robot, [run.read_q(robot), *path[nearest:]], gripper,
                             feedback_callback=run.feedback(arm), precise=precise, **motion)
    return ok


FAR_DEG = 30.0           # follow(): a move that ends further than this from its last pose is done again, once


def held_up(cmd_z, real_z, lag, lag_limit, stall, last=2):
    """Whether the table holds the arm up: it is more than lag_limit [m] behind its command (over the start's lag)
    AND it has (nearly) stopped going down: over the last `last` steps its real height fell by less than `stall` x
    what the command fell. An arm moving freely also trails its command by a few mm (the servos' tracking), but it
    keeps going down; on the table it stops. cmd_z, real_z: the heights so far [m]."""
    if lag <= lag_limit or len(cmd_z) <= last:
        return False
    commanded = cmd_z[-1 - last] - cmd_z[-1]
    went = real_z[-1 - last] - real_z[-1]
    return commanded > 0 and went < stall * commanded


def settle(run, arm, q, timeout=None, still_deg=0.3):
    """Send q and wait until the arm is still there (its joints move less than still_deg between two readings,
    three times running), at most fold_half.settle_s: a touch starts from a still arm."""
    robot = run.robots[arm]
    timeout = float(run.s["fold_half"].get("settle_s", 1.5)) if timeout is None else timeout
    send_pose(robot, q)
    run.moved(arm, q)
    last, still, start = None, 0, time.monotonic()
    while time.monotonic() - start < timeout:
        run.check()
        time.sleep(0.05)
        try:
            now = np.degrees(np.asarray(run.read_q(robot), float))
        except Exception:                        # noqa: BLE001
            return
        if last is not None and float(np.max(np.abs(now - last))) < still_deg:
            still += 1
            if still >= 3:
                return
        else:
            still = 0
        last = now


def touch(run, arm, line, after, step, dt=0.05, expected=None, label="touch"):
    """Down `line` (poses, `step` apart) until the fingertips are on the table, the cloth under them: the motors'
    current rises over the baseline by fold_half.contact_ma twice running, or the arm stays behind where it is sent
    (its real TCP fold_half.contact_lag [m] higher than the commanded one, over the start's lag, AND it has stopped
    going down: held_up; twice running: the table holds it up although the current hardly rises). Then to the pose `after` [m] past the contact (negative:
    back up over it). expected: the line's index where the model expects the table (the log says how far from it the
    contact was felt).
    NEAR THE TABLE IT GOES DOWN SLOWLY: from fold_half.contact_above_max over the expected table on, a step takes
    fold_half.touch_slow_dt [s] (0.12: 2 mm steps = 17 mm/s) instead of dt (36 mm/s). At full speed the current had
    risen only 0-11 mA when the line ended, 6-10 mm into the table; where it was felt it had taken six steps to
    build up (run 2026-11-26 14:36).
    A FALL counts too (fold_half.contact_fall_ma, 0 = off): on the table a motor that was carrying the arm is
    relieved and its current DROPS (blue's put-down that run: wrist_flex -45, shoulder_lift -30 mA, no rise at all). Returns (the pose it ends at, the pose at the contact, whether contact was felt). Every
    reading goes to the current log and to touch.csv."""
    from games.cloth_folding.fold_half import read_current_ma

    s = run.s
    robot = run.robots[arm]
    ik = run.iks[arm]
    threshold = float(s["fold_half"]["contact_ma"])
    fall = float(s["fold_half"].get("contact_fall_ma", 0.0) or 0.0)
    slow_dt = max(dt, float(s["fold_half"].get("touch_slow_dt", dt) or dt))
    lag_limit = float(s["fold_half"].get("contact_lag", 0.004))
    stall = float(s["fold_half"].get("contact_stall", 0.3))
    baseline, lag0, rise_count, contact, why = None, None, 0, None, ""
    cmd_hist, real_hist = [], []
    rise = np.zeros(len(TOUCH_MOTORS))
    settle(run, arm, line[0])                        # still: a moving arm's current jumps (a false contact)
    # a contact felt this much above where the model has the table is not the table (the arm moving): go on down
    earliest = 0 if expected is None else max(0, int(expected - float(s["fold_half"]["contact_above_max"]) / step))
    for i, q in enumerate(line):
        run.check()
        send_pose(robot, q)
        run.moved(arm, q)
        time.sleep(slow_dt if expected is not None and i >= earliest else dt)
        currents = np.array([read_current_ma(robot, m) for m in TOUCH_MOTORS])
        cmd_z = float(ik.frame(q)[0][2])
        try:
            real_z = float(ik.frame(run.read_q(robot))[0][2])
        except Exception:                        # noqa: BLE001  (no joint reading: the current alone decides)
            real_z = cmd_z
        lag = real_z - cmd_z
        cmd_hist.append(cmd_z)
        real_hist.append(real_z)
        if baseline is None or i < 3:
            baseline = currents if baseline is None else 0.7 * baseline + 0.3 * currents
            lag0 = lag if lag0 is None else 0.7 * lag0 + 0.3 * lag
            run.currents.add(arm, "touch", dict(zip(TOUCH_MOTORS, currents - baseline)), threshold)
            run.touch_row([f"{time.time():.3f}", arm, label, i, f"{cmd_z * 1000:.1f}", f"{real_z * 1000:.1f}",
                           f"{(lag - lag0) * 1000:.1f}", *[f"{v:.0f}" for v in currents - baseline], ""])
            continue
        rise = currents - baseline
        by_fall = fall > 0 and float(np.min(rise)) < -fall
        by_current = np.max(rise) > threshold or by_fall
        by_lag = lag_limit > 0 and held_up(cmd_hist, real_hist, lag - lag0, lag_limit, stall)
        run.currents.add(arm, "touch", dict(zip(TOUCH_MOTORS, rise)), threshold)
        rise_count = rise_count + 1 if (by_current or by_lag) and i >= earliest else 0
        run.touch_row([f"{time.time():.3f}", arm, label, i, f"{cmd_z * 1000:.1f}", f"{real_z * 1000:.1f}",
                       f"{(lag - lag0) * 1000:.1f}", *[f"{v:.0f}" for v in rise],
                       ("fall" if by_fall else "current" if by_current else "") + ("+lag" if by_lag else "")])
        if rise_count >= 2:
            contact = i - 1
            why = ((f"{-np.min(rise):.0f} mA UNDER the start (a motor relieved by the table)" if by_fall
                    and not np.max(rise) > threshold else f"{np.max(rise):.0f} mA over the start")
                   + (", " if by_lag else "")
                   + (f"the arm {(lag - lag0) * 1000:.0f} mm behind its command" if by_lag else ""))
            break
    if contact is None:
        run.currents.event(arm, "no contact")
        run.log(f"  {arm}: no contact felt down to the line's end ({len(line)} steps, the last "
                f"{np.max(rise):.0f} mA over the start, {np.min(rise):.0f} at the lowest; threshold "
                f"{threshold:.0f} mA{f', a fall of {fall:.0f}' if fall > 0 else ''}"
                f"{f', lag {lag_limit * 1000:.0f} mm' if lag_limit > 0 else ''}: "
                f"see touch.csv)")
        return line[-1], line[-1], False
    stop = int(np.clip(contact + int(round(after / step)), 0, len(line) - 1))
    for q in [line[j] for j in (range(i - 1, stop - 1, -1) if stop < i else range(i + 1, stop + 1))]:
        send_pose(robot, q)
        run.moved(arm, q)
        time.sleep(dt)
    run.currents.event(arm, f"contact, {'up' if after < 0 else 'down'} {abs(after) * 1000:.0f} mm")
    where = ""
    if expected is not None:
        off = (expected - contact) * step * 1000.0
        where = f"; the table felt {abs(off):.0f} mm {'ABOVE' if off > 0 else 'below'} where the model has it"
    run.log(f"  {arm}: contact at step {contact} ({why}){where}; "
            f"{'up' if after < 0 else 'pressed'} {abs(after) * 1000:.0f} mm")
    return line[stop], line[contact], True


def line_down(ik, xy, z_top, z_bottom, step, outward, seed, z_must=None):
    """Joint poses down a vertical line from z_top to z_bottom. z_must: the line may stop early where the arm runs out
    of reach, once it is at or below this height (the search for the table under the expected contact: stretched far
    out the arm reaches the table but not much below it)."""
    zs = np.arange(z_top, z_bottom - 1e-9, -step)
    if z_must is None:
        return ik.path([np.array([xy[0], xy[1], z]) for z in zs], outward, seed)
    out, q = [], np.asarray(seed, float)
    for z in zs:
        q1 = ik.solve(np.array([xy[0], xy[1], z]), outward, q)
        if q1 is None:
            if out and z <= z_must + step:
                return out
            raise RuntimeError(f"no pose at {np.round([xy[0], xy[1], z], 3)} (out of reach?)")
        out.append(q1)
        q = q1
    return out


def home(run, arm, grip=None):
    """To the home pose; at motion.home_speed / home_accel [deg/s, deg/s^2] when set (nothing in hand, out of the
    camera's way as fast as the arm goes), else at the travel speed."""
    from hardware.arm import HOME_Q, follow_path

    m = run.s.get("motion", {})
    if m.get("home_speed"):
        run.check()
        robot = run.robots[arm]
        return follow_path(robot, [run.read_q(robot), list(HOME_Q)], grip, feedback_callback=run.feedback(arm),
                           precise=False, speed=float(m["home_speed"]),
                           accel=float(m.get("home_accel", m.get("travel_accel", 300.0))),
                           max_lag=float(m.get("home_max_lag", 15.0)))
    follow(run, arm, [list(HOME_Q)], grip, precise=False)


# ---------------------------------------------------------------------------------------------- drags
def radial(arm, xy):
    from core import arms as arm_config

    b = arm_config.base(arm)
    r = np.asarray(xy, float) - np.array([b["x"], b["y"]])
    return r / max(np.linalg.norm(r), 1e-9)


def _turned(v, deg):
    c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]])


def drag_motion(run, plan, contact_tcp_z=None):
    """The joint poses of one drag: over the contact point, the touch line down, the drag along the path (the
    fingertip drag.hover over the contact height), and up. contact_tcp_z: the TCP's height where the contact was felt
    (None: where it is expected).

    The closed fingers press, so the way they point does not matter: when the arm cannot reach the press point with
    the fixed finger pointing straight away from its base (far out to its side the wrist runs out of turn: 2026-11-23,
    the outer cloth's corner), the fingers are turned by drag.finger_turns (deg) instead, the last that worked first.
    A drag whose end is out of reach is done as far as it reaches (at least drag.min_drag), not dropped. Raises
    RuntimeError when the press point or the start of the drag cannot be reached."""
    d = run.s["drag"]
    out_sign = 1.0 if plan.arm == "follower_pink" else -1.0     # outward: towards pink's +y, blue's -y
    turns = [out_sign * float(t) for t in d.get("finger_turns", [0, 90, 45])]
    last = getattr(run, "finger_turn", {}).get(plan.arm)
    if last is not None and last in turns:
        turns = [last] + [t for t in turns if t != last]
    error, best = None, None
    for turn in turns:
        try:
            motion, reached, whole = _drag_motion(run, plan, contact_tcp_z, turn)
        except RuntimeError as e:
            error = e
            continue
        if best is None or whole or reached > best[1] + 1e-3:
            best = (turn, reached, whole, motion)
        length = float(np.sum(np.linalg.norm(np.diff(np.asarray(plan.path, float), axis=0), axis=1)))
        if whole or reached >= 0.3 * length:       # a good part of it: no ~15 s on the other turns (another press
            break                                  # point that goes all the way is tried in drag_step instead)
    # a drag the arm can only do part of with one finger turn may go further with another (an arc out to the side:
    # the wrist runs out of turn half way): the turn that drags furthest
    if best is not None:
        turn, reached, whole, motion = best
        length = float(np.sum(np.linalg.norm(np.diff(np.asarray(plan.path, float), axis=0), axis=1)))
        run.motion_fraction = 1.0 if whole else reached / max(length, 1e-6)   # how much of the drag the arm does
        if not whole:
            run.log(f"  {plan.arm}: the drag's end is out of reach: dragged {reached * 1000:.0f} mm of it, as far as "
                    f"it reaches")
        if not hasattr(run, "finger_turn"):
            run.finger_turn = {}
        if turn != 0.0 and run.finger_turn.get(plan.arm) != turn:
            run.log(f"  {plan.arm}: the fingers turned {turn:+.0f} deg for this drag (straight out is out of reach)")
        run.finger_turn[plan.arm] = turn
        return motion
    raise error


def _drag_motion(run, plan, contact_tcp_z, turn):
    from hardware.gripper import tip_below_grasp
    from hardware.arm import HOME_Q

    s, d = run.s, run.s["drag"]
    ik = run.iks[plan.arm]
    z0 = contact_height(s)
    tip = tip_below_grasp()
    xy = plan.contact

    def way(p):
        return _turned(radial(plan.arm, p), turn)

    out = way(xy)
    if ik.solve(np.array([xy[0], xy[1], z0]), out, HOME_Q) is None:      # one quick test: this way at all?
        raise RuntimeError(f"{plan.arm}: no pose at {np.round([xy[0], xy[1], z0], 3)} (out of reach?)")
    # over the press point drag.approach_height up, or lower when the arm cannot reach that high there: stretched out
    # (a cloth's far side) it can touch the table but not hover 8 cm over it (2026-11-23: refused, teleop reached it)
    heights = [float(d["approach_height"])] + [h for h in d.get("approach_low", [0.025, 0.015])
                                               if h < float(d["approach_height"])]
    for k, h in enumerate(heights):
        try:
            # over the press point at h, then straight down (no current read) to drag.touch_from over the table:
            # the touch (slow, reading the current) only from there
            start = min(h, float(d.get("touch_from", h)))
            above = ik.path([np.array([xy[0], xy[1], z0 + h]), np.array([xy[0], xy[1], z0 + start])], out, HOME_Q)
            line = line_down(ik, xy, z0 + start, z0 - float(d["touch_max"]), float(d["touch_step"]), out, above[-1],
                             z_must=z0)
            approach = h
            break
        except RuntimeError:
            if k == len(heights) - 1:
                raise
    zc = z0 if contact_tcp_z is None else contact_tcp_z
    tilt0 = 0.0
    tip_z = zc - tip * math.cos(math.radians(tilt0)) + float(d["hover"])
    poses, q, done, whole = [], line[0], [], True
    for p in plan.path:
        z = tip_z + tip
        q1 = ik.solve(np.array([p[0], p[1], z]), way(p), q, quick=True)       # along the drag: from the last
        if q1 is not None:
            tilt = ik.tilt(q1)
            if tilt > 3.0:                   # tilted: the fingertip is higher under the same TCP
                q1 = ik.solve(np.array([p[0], p[1], tip_z + tip * math.cos(math.radians(tilt))]), way(p), q1,
                              quick=True)
        if q1 is None:
            reached = float(np.linalg.norm(np.asarray(done[-1], float) - np.asarray(plan.path[0], float))) if done else 0.0
            if reached < float(d.get("min_drag", 0.03)):
                raise RuntimeError(f"{plan.arm}: the drag cannot reach ({p[0]:.3f}, {p[1]:.3f})")
            whole = False
            break
        poses.append(q1)
        done.append(p)
        q = q1
    end = done[-1]
    up = None
    for h in sorted({float(d["approach_height"]), approach}, reverse=True):
        try:
            up = ik.path([np.array([end[0], end[1], tip_z + tip + h])], way(end), q)
            break
        except RuntimeError:
            continue
    if up is None:
        up = ik.path([np.array([end[0], end[1], tip_z + tip + 0.015])], way(end), q)
    reached = float(np.linalg.norm(np.asarray(end, float) - np.asarray(plan.path[0], float)))
    return (above, line, poses, up), reached, whole


def inward(cloth, plan, min_edge, s):
    """The drag `plan` with its press point moved towards the cloth's middle (its outline's centre) until it is
    min_edge inside the outline, the finger path shifted with it; None when it cannot be (the cloth too narrow) or
    the arm cannot reach the shifted path."""
    from games.cloth_folding.drag import DragPlan, reachable

    contact = np.asarray(plan.contact, float)
    centre = np.asarray(cloth.corners_table, float).mean(axis=0)
    toward = centre - contact
    dist = float(np.linalg.norm(toward))
    if dist < 1e-6:
        return None
    for k in range(1, 41):
        p = contact + toward * (k / 40.0)
        if edge_distance(cloth, p) >= min_edge:
            break
    else:
        return None
    path = np.asarray(plan.path, float) + (p - contact)
    if not reachable(plan.arm, path, s):
        return None
    return DragPlan(plan.arm, p, path, plan.start, plan.predicted, plan.error)


def arm_name(arm):
    return arm.replace("follower_", "")


def overshoot(plan, s):
    """The drag's path carried on past its end by drag.overshoot [m] in the direction it ends in: the cloth slips
    behind the finger and stops short of where the tow model puts it (2026-11-23: the middle cloths took a few goes).
    The plan as it was when the longer path is out of reach."""
    from games.cloth_folding.drag import DragPlan, reachable

    extra = float(s["drag"].get("overshoot", 0.0))
    path = np.asarray(plan.path, float)
    if extra <= 0 or len(path) < 2:
        return plan
    end_dir = path[-1] - path[max(0, len(path) - 4)]
    n = float(np.linalg.norm(end_dir))
    if n < 1e-6:
        return plan
    step = float(s["drag"]["step"])
    more = [path[-1] + end_dir / n * min(extra, step * (i + 1)) for i in range(int(np.ceil(extra / step)))]
    longer = np.vstack([path, more])
    if not reachable(plan.arm, longer, s):
        return plan
    return DragPlan(plan.arm, plan.contact, longer, plan.start, plan.predicted, plan.error)


# ---------------------------------------------------------------------------------------------- planning processes
# The heavy arm calculations of the moves known from the first look (plan B's sweeps) are worked out in separate
# processes (one PyBullet each, no GIL): both arms at once, and the next sweep while the arms do the first.
_WORKER = {}


def _sweep_job(arm, s, plan):
    """In a planning process: the sweep's motion, the finger turn it found and its drag at the no-contact height."""
    from types import SimpleNamespace

    if arm not in _WORKER:
        _WORKER[arm] = ArmIK(arm, s)
    shadow = SimpleNamespace(s=s, iks={arm: _WORKER[arm]}, log=lambda *a, **k: None, finger_turn={})
    motion = drag_motion(shadow, plan)
    turn = shadow.finger_turn.get(arm, 0.0)
    z_nc = contact_height(s) - float(s["drag"]["no_contact_depth"])
    try:
        (_, _, poses, up), _, _ = _drag_motion(shadow, plan, z_nc, turn)
        nocontact = (poses, up)
    except RuntimeError:
        nocontact = None
    _WORKER[arm].cache_save()
    return motion, turn, nocontact


def _warm_job(kind, s, *args):
    """In a planning process: the usual moves of the round worked out ahead (their poses go back to the main
    program's remembered poses, so the live plans start next to an answer). kind: "fold1" / "fold2" (the folds at
    the zone's usual corners), "drag" (pose, target: a drag into the zone or to a park spot). {arm: poses}."""
    from types import SimpleNamespace

    from games.cloth_folding.drag import Pose, target_pose

    for arm in ("follower_pink", "follower_blue"):
        if arm not in _WORKER:
            _WORKER[arm] = ArmIK(arm, s)
    shadow = SimpleNamespace(s=s, iks=_WORKER, log=lambda *a, **k: None, finger_turn={})
    try:
        if kind in ("fold1", "fold2"):
            side = float(s["cloth"]["side"])
            size = (side, side) if kind == "fold1" else (side, side / 2)
            pose = target_pose("zone" if kind == "fold1" else "turned", size, s)
            corners = [pose.to_world((a * size[0] / 2, b * size[1] / 2)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            grips = choose_corners(np.array(corners))
            plan_fold(shadow, grips, fold_settings(s, kind), np.asarray(pose.centre, float))
        elif kind == "drag":
            start, target = args
            plan = plan_drag(start, target, s)
            if plan is not None:
                drag_motion(shadow, plan)
    except Exception:                            # noqa: BLE001 (only a head start)
        pass
    out = {}
    for arm, ik in _WORKER.items():
        ik.cache_save()
        out[arm] = dict(ik._cache)
    return out


class Planners:
    """A pool of planning processes (spawned: nothing of PyBullet or the cameras copied over); jobs by key."""

    def __init__(self, n=3):
        import concurrent.futures as cf
        import multiprocessing as mp

        self.pool = cf.ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"))
        self.jobs = {}

    def submit(self, key, fn, *args):
        self.jobs[key] = self.pool.submit(fn, *args)

    def result(self, key, timeout=120.0):
        job = self.jobs.pop(key, None)
        if job is None:
            return None
        try:
            return job.result(timeout=timeout)
        except Exception:                        # noqa: BLE001 (worked out here instead)
            return None

    def ready(self, prefix):
        """The results of the finished jobs whose key starts with prefix (not waiting for the others)."""
        out = []
        for key in [k for k in self.jobs if isinstance(k, tuple) and k and k[0] == prefix]:
            if self.jobs[key].done():
                job = self.jobs.pop(key)
                try:
                    out.append(job.result())
                except Exception:                # noqa: BLE001
                    pass
        return out

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


def edge_distance(cloth, xy):
    """How far [m] the point (TABLE xy) is inside the cloth's outline as seen (the corners of its segmented region);
    negative: outside it."""
    import cv2

    poly = (np.asarray(cloth.corners_table, float) * 1000.0).astype(np.float32).reshape(-1, 1, 2)
    return float(cv2.pointPolygonTest(poly, (float(xy[0]) * 1000.0, float(xy[1]) * 1000.0), True)) / 1000.0


def drag_step(run, name, target_for=None, arms=None, tolerance=None, limit=None):
    """Drag the cloth to the step's target pose (zone / turned; or target_for(pose): park): look, plan, drag, look
    again, until it is within drag.tolerance_m / tolerance_deg (or `tolerance` (m, deg)); drag.max_drags (or
    `limit`) 0: no limit; q stops it. arms: only these drag (default both)."""
    s, d = run.s, run.s["drag"]
    target_name = {"zone": "zone", "turn": "turned"}.get(name)
    limit = int((d["max_drags"] if limit is None else limit) or 0)   # 0: no limit, drag until it is close enough
    tol_m, tol_deg = (float(d["tolerance_m"]), float(d["tolerance_deg"])) if tolerance is None else tolerance
    import itertools

    last, misses = None, 0                               # the last drag (plan, the pose before it), misses in a row
    for k in (itertools.count() if limit <= 0 else range(limit + 1)):
        cloth = run.look(f"{name}: where is it")
        pose = pose_from_corners(cloth.corners_table)
        side = float(s["cloth"]["side"])
        if max(pose.size) > float(d["merged_factor"]) * side:
            # far bigger than one cloth: two (or more) cloths touching, seen as one; dragging cannot fix that
            raise RuntimeError(f"what is seen is {pose.size[0] * 1000:.0f} x {pose.size[1] * 1000:.0f} mm, bigger "
                               f"than one {side * 1000:.0f} mm cloth: two cloths touching? (pull them apart)")
        target = target_for(pose) if target_for is not None else target_pose(target_name, pose.size, s)
        run.show_target(target)
        err_m, err_deg = float(np.linalg.norm(pose.centre - target.centre)), math.degrees(angle_error(pose, target))
        run.log(f"  {name}: {err_m * 1000:.0f} mm and {err_deg:.0f} deg from the target")
        if err_m <= tol_m and err_deg <= tol_deg:
            run.results.append((name, f"in place: {err_m * 1000:.0f} mm, {err_deg:.0f} deg off"))
            return True
        if limit > 0 and k == limit:
            break
        # an arm over the cloth (part of it hidden, its outline guessed there): an arm away from home goes home and
        # it is looked at again; with the arm at home the drag is done by the other arm first (it pulls it out)
        prefer = arms
        over = run.arm_over(cloth)
        if over is not None:
            if not run.at_home(over):
                run.log(f"  {name}: {over} is over the cloth: home, then look again")
                home(run, over)
                continue
            if arms is None or len(arms) > 1:
                prefer = tuple(a for a in (arms or ("follower_pink", "follower_blue")) if a != over)
                run.log(f"  {name}: the cloth is partly under {over} (at home): the other arm drags first")
        # a drag that hardly moved the cloth missed it (the finger slid over it): the same drag again, the press
        # point further into the cloth each miss in a row (drag.miss_step), pressed deeper and faster
        excluded, plan, motion = set(), None, None
        if last is not None:
            before = last[1]
            moved = float(np.linalg.norm(pose.centre - before.centre))
            turned = math.degrees(angle_error(pose, before))
            if moved < float(d["miss_m"]) and turned < float(d["miss_deg"]):
                misses += 1
                run.log(f"  {name}: the last drag missed the cloth (it moved {moved * 1000:.0f} mm, {turned:.0f} deg): "
                        f"miss {misses} in a row, pressing {min(misses * float(d['miss_step']), 1.0) * 1000:.0f} mm "
                        f"further into it")
                retry = deeper(last[0], pose, misses, s)
                if retry is not None:
                    try:
                        plan, motion = retry, drag_motion(run, retry)
                    except RuntimeError as error:
                        run.log(f"  ({error}: another press point)")
                        plan = None
                if plan is None:
                    excluded.add((last[0].arm, round(float(last[0].contact[0]), 3), round(float(last[0].contact[1]), 3)))
            else:
                misses = 0
        search_until = time.monotonic() + float(d.get("plan_time", 20.0))   # no long pauses on unreachable spots
        partial_tries, best_partial = 0, None
        for _ in range(8 if plan is None else 0):
            if time.monotonic() > search_until:
                run.log(f"  {name}: no reachable drag found within {float(d.get('plan_time', 20.0)):.0f} s")
                plan = None
                break
            # always pulled, never pushed: the press point on the side the cloth moves towards (drag.min_pull; the
            # turn twists the half: drag.turn_min_pull); none reachable like that: at least not against it (0)
            base_pull = d["min_pull"]
            # the drag into the folding zone: pulled and turned as before (a corner pressed, the sheet turned square
            # on the way in: it worked best on the big cloths), drag.zone_min_pull
            pulls = [float(d.get("turn_min_pull", 0.0)) if name == "turn" else
                     float(d.get("zone_min_pull", base_pull)) if name == "zone" else float(base_pull)]
            if pulls[0] > 0.0:
                pulls.append(0.0)
            try:
                for mp in pulls:
                    d["min_pull"] = mp
                    for arm_set in ([prefer] if prefer == arms else [prefer, arms]):
                        pressed = getattr(run, "press", None) is not None
                        plan = plan_drag(pose, target, s, exclude=excluded, press_near=press_point(run, pose),
                                         press_strict=pressed and run.s["layout"].get("press_mode", "closest") == "strict",
                                         press_closest=pressed and run.s["layout"].get("press_mode", "closest") == "closest",
                                         **({} if arm_set is None else {"arms": tuple(arm_set)}))
                        if plan is not None:
                            break
                    if plan is not None:
                        if mp < pulls[0]:
                            run.log(f"  ({name}: no drag pulling it straight from the front is reachable: pressed "
                                    f"from the side)")
                        break
            finally:
                d["min_pull"] = base_pull
            if plan is None:
                break
            min_edge = getattr(run, "min_edge", None)
            min_edge = float(d.get("min_edge", 0.05) if min_edge is None else min_edge)
            min_edge = min(min_edge, 0.4 * float(min(pose.size)))    # a half / quarter: as far in as it allows
            if name == "zone":                       # as before: pressed nearer the corner, so it turns too
                min_edge = min(min_edge, float(d.get("zone_min_edge", min_edge)))
            if name == "turn":
                # the turn of the half twists it: pressed near its edge (drag.turn_min_edge), never moved to its
                # middle line (2026-11-23: pressed there it was pushed across and back, 8 drags, never turned)
                min_edge = float(d.get("turn_min_edge", 0.03))
            planned = (plan.arm, round(float(plan.contact[0]), 3), round(float(plan.contact[1]), 3))
            edge = edge_distance(cloth, plan.contact)
            if edge < min_edge:
                # too near the cloth's edge as seen (its segmented outline): the finger slides off it (2026-11-23,
                # the half-folded cloth's turn: the top layer slid off the bottom one). The same drag pressed further
                # in, towards the cloth's middle, until min_edge inside (the tow model plans from drag.inset: a turn
                # of the 15 cm wide half needs presses off its centre line)
                moved = inward(cloth, plan, min_edge, s)
                if moved is None:
                    run.log(f"  (the press point ({plan.contact[0]:.3f}, {plan.contact[1]:.3f}) is {edge * 1000:.0f} mm "
                            f"from the cloth's edge and cannot be moved in: another press point)")
                    excluded.add((plan.arm, round(float(plan.contact[0]), 3), round(float(plan.contact[1]), 3)))
                    plan = None
                    continue
                run.log(f"  (the press point ({plan.contact[0]:.3f}, {plan.contact[1]:.3f}) is {edge * 1000:.0f} mm from "
                        f"the cloth's edge: pressed {min_edge * 1000:.0f} mm in, at ({moved.contact[0]:.3f}, "
                        f"{moved.contact[1]:.3f}))")
                plan = moved
            if name != "turn":                       # the turn as planned: past its end it overturns
                plan = overshoot(plan, s)
            try:
                motion = drag_motion(run, plan)
                frac = float(getattr(run, "motion_fraction", 1.0))
                if frac < 0.95 and partial_tries < 2 and time.monotonic() < search_until:
                    # the arm can do only part of this drag (the cloth would stop short of the zone): another
                    # press point the arm can drag all the way, if there is one; else the best of these
                    if best_partial is None or frac > best_partial[2]:
                        best_partial = (plan, motion, frac)
                    run.log(f"  ({name}: {arm_name(plan.arm)} reaches only {frac * 100:.0f}% of this drag: another "
                            f"press point)")
                    excluded.add((plan.arm, round(float(plan.contact[0]), 3), round(float(plan.contact[1]), 3)))
                    excluded.add(planned)
                    partial_tries += 1
                    plan = None
                    continue
                break
            except RuntimeError as error:
                run.log(f"  ({error}: another press point)")
                excluded.add((plan.arm, round(float(plan.contact[0]), 3), round(float(plan.contact[1]), 3)))
                excluded.add(planned)                # the planner's own point too: not planned (and moved in) again
                plan = None
        if plan is None and best_partial is not None:     # none all the way: the one that goes furthest
            plan, motion = best_partial[0], best_partial[1]
        if plan is None:
            run.results.append((name, "no reachable drag found"))
            run.log(f"  {name}: no reachable drag towards the target")
            return False
        from games.cloth_folding.drag import pose_error

        now_err = pose_error(pose, target, s)
        if misses == 0 and plan.error >= now_err - float(d.get("min_gain", 0.005)):
            # the tow model says this drag leaves it no nearer (e.g. pressing the far side and pushing it across: it
            # crumples): not done
            run.results.append((name, "no drag gets it nearer"))
            run.log(f"  {name}: the best reachable drag would leave it {plan.error * 1000:.0f} mm(-equivalent) off, "
                    f"no nearer than now ({now_err * 1000:.0f}): not done")
            return False
        do_drag(run, plan, motion, f"{name} {k + 1}", misses)
        last = (plan, pose)
    run.results.append((name, f"not in place after {limit} drags: {err_m * 1000:.0f} mm, "
                              f"{err_deg:.0f} deg off"))
    return False


def do_drag(run, plan, motion, label, misses=0):
    """One drag: over the press point, down until the current feels the cloth, along the path, up, home. misses:
    the drags before it that missed the cloth in a row: pressed drag.miss_press_step deeper per miss (at most
    drag.miss_press_max) and dragged at drag.miss_speed."""
    _s, d = run.s, run.s["drag"]
    arm = plan.arm
    above, line, _, _ = motion
    run.log(f"  drag ({label}) with {arm}: press at ({plan.contact[0]:.3f}, {plan.contact[1]:.3f}), "
            f"{len(plan.path)} points; the tow model ends it {plan.error * 1000:.0f} mm(-equivalent) from the target")
    path_xyz = [np.array([p[0], p[1], 0.003]) for p in plan.path]
    run.views.add_path(arm, path_xyz)
    with run.lock:
        run.shared["targets"] = {arm: plan.path[-1]}
        run.shared["grips"] = {}
    run.step(arm, f"{label}: over the press point, fingers closed")
    follow(run, arm, above, 0.0, precise=False)
    hover = -float(d["hover"])
    expected = int(round(min(float(d["approach_height"]), float(d.get("touch_from", 1.0))) / float(d["touch_step"])))
    run.touched()
    if d.get("touch", True):
        run.step(arm, f"{label}: touching down (current)")
        _, at_contact, felt = touch(run, arm, line, hover, float(d["touch_step"]), expected=expected, label=label)
    else:
        felt = False                             # drag.touch false: straight to drag.no_contact_depth (the current
        #                                          never felt the cloth on a drag: the touch only cost time)
    if felt:
        contact_z = run.iks[arm].frame(at_contact)[0][2]
    else:
        # the current hardly rises on the real arms (touch.csv, 2026-11-21: never near contact_ma on any touch), but
        # the line went drag.touch_max under the expected table and the arm slowed there: the finger is on the cloth.
        # Drag as if the table were drag.no_contact_depth under where the model has it (pressed into the cloth)
        # instead of skipping the drag (the turn then never happened and fold2 folded the wrong way)
        depth = float(d["no_contact_depth"])
        contact_z = contact_height(run.s) - depth
        if d.get("touch", True):
            run.log(f"  {arm}: WARNING no contact felt by the current within {float(d['touch_max']) * 1000:.0f} mm "
                    f"under the expected table: dragging {depth * 1000:.0f} mm under it (drag.no_contact_depth)")
    extra = min(misses * float(d.get("miss_press_step", 0.0)), float(d.get("miss_press_max", 0.0)))
    if extra > 0:
        contact_z -= extra
        run.log(f"  {arm}: after {misses} miss(es): pressing {extra * 1000:.0f} mm deeper")
    turn = getattr(run, "finger_turn", {}).get(arm)
    prepared = getattr(run, "prepared_drag", None)
    if not felt and prepared is not None and extra <= 0:
        poses, up = prepared                     # worked out beforehand in a planning process
    else:
        try:                                     # the turn found when it was planned: no search over the turns again
            (_, _, poses, up), _, _ = _drag_motion(run, plan, contact_z, 0.0 if turn is None else turn)
        except RuntimeError:
            _, _, poses, up = drag_motion(run, plan, contact_z)
    run.step(arm, f"{label}: dragging ({len(poses)} poses)")
    run.touched()
    # the next look follows it where it should end, or where it was (a drag that did not move it)
    run.target_xy = np.array([np.asarray(plan.predicted.centre, float), np.asarray(plan.start.centre, float)])
    # the drag's end only roughly: no 3 s settle for the last degree (the cloth is looked at again anyway)
    speed = getattr(run, "drag_speed", None) or float(d["miss_speed"] if misses else d["speed"])
    follow(run, arm, poses, None, speed=speed, precise=False)
    run.step(arm, f"{label}: lifting, home")
    follow(run, arm, up, None, precise=False)
    if getattr(run, "stay_after_drag", False):       # the next drag follows at once (fast_fold.py): not home first
        return
    home(run, arm)
    run.step(arm, "waiting")


# ---------------------------------------------------------------------------------------------- folds
def fold_settings(s, name):
    """fold_half's settings with the fold's own (fold1 / fold2) over them."""
    return {**s["fold_half"], **s["fold"], **s.get(name, {})}


def grip_tcp(corner, along, f, inward=None):
    """Where the TCP goes to hold `corner`: the fixed finger's middle fold.inset inside the corner along the side edge
    and fold.inset_across in from that edge (towards the cloth's middle: `inward`, unit xy), so a small miss still
    lands on cloth; the moving jaw outside the cloth on the near side (the TCP between them): the fixed finger
    points along +along."""
    from hardware.gripper import FINGER_THICK, FIXED_FACE

    p = np.asarray(corner, float) + along * (float(f["inset"]) - (FIXED_FACE + FINGER_THICK / 2))
    if inward is not None:
        p = p + np.asarray(inward, float) * float(f.get("inset_across", 0.0))
    return p


def fixed_direction(along, f):
    """The direction (xy) the IK is asked to point the fixed finger for a fold grip: +along (the fixed finger on
    the corner, the moving jaw outside), turned 180 deg with fold.roll_180: on the real arms the fixed finger is
    then on the corner (with +along the IK's fixed finger came down outside the cloth and the moving jaw on it)."""
    along = np.asarray(along, float)
    return -along if f.get("roll_180", False) else along


def inward_of(grip, centre):
    """The unit direction across the side edge `grip.along` towards the cloth's middle (xy)."""
    along = np.asarray(grip.along, float)
    across = np.array([-along[1], along[0]])
    return across if float((np.asarray(centre, float) - grip.corner) @ across) > 0 else -across


def plan_fold(run, grips, f, centre):
    """Each arm's poses up to the arch's peak (planned before anything moves): over the grip point, the touch
    line, the arch up. Raises RuntimeError when out of reach."""
    from hardware.arm import HOME_Q

    plans = {}
    z0 = contact_height(run.s)
    for arm, g in grips.items():
        ik = run.iks[arm]
        inward = inward_of(g, centre)
        xy = grip_tcp(g.corner, g.along, f, inward)
        out = fixed_direction(g.along, f)
        above = ik.path([np.array([xy[0], xy[1], z0 + float(f["approach_height"])])], out, HOME_Q)
        line = line_down(ik, xy, z0 + float(f["approach_height"]), z0 - float(f["press_max"]), 0.002, out, above[-1])
        target = grip_tcp(placed_at(g.target, g.along, f), g.along, f, inward)
        pressed_z = z0 - float(f["press_depth"])
        # first straight up (slowly: the pinched cloth comes off the table with the jaws, not out of them)
        rise = float(f["lift_first"])
        lift = ik.path([np.array([xy[0], xy[1], z]) for z in np.linspace(pressed_z, pressed_z + rise, 6)[1:]], out,
                       line[-1])
        start = np.array([xy[0], xy[1], pressed_z + rise])
        end = np.array([target[0], target[1], z0 + float(f["place_above"])])
        if f.get("path", "arch") in ("lift", "fillet"):
            # straight up over the grip to lift_height over the table: climbed in steps from the grip, each pose
            # from the one before, up to where the arm still reaches (a pose found on its own at the top may not be
            # reachable going up); at least lift_min, else fold2 is not planned
            zs = np.arange(start[2], z0 + float(f["lift_height"]) + 1e-9, float(f["step"]))
            if zs[-1] < z0 + float(f["lift_height"]) - 1e-6:
                zs = np.append(zs, z0 + float(f["lift_height"]))
            climbed, q = [start], lift[-1]
            for z in zs[1:]:
                q = ik.solve(np.array([xy[0], xy[1], z]), out, q)
                if q is None:
                    break
                climbed.append(np.array([xy[0], xy[1], z]))
            top = climbed[-1][2]
            if top - z0 < float(f["lift_min"]) - 1e-6:
                raise RuntimeError(f"{arm}: goes straight up only {(top - z0) * 100:.0f} cm over ({xy[0]:.3f}, "
                                   f"{xy[1]:.3f}) (fold2.lift_min {float(f['lift_min']) * 100:.0f} cm)")
            pts = np.array(climbed)
            run.log(f"  {arm}: straight up to {(top - z0) * 100:.0f} cm over the table (as high as it reaches there, "
                    f"aiming for {float(f['lift_height']) * 100:.0f}), then down onto the far corner")
        else:
            pts = arch(start, end, float(f["arch_height"]), float(f["arch_peak"]), float(f["arch_width"]),
                       float(f["step"]), part=(0.0, float(f["arch_peak"])))
        up = ik.path(pts[1:], out, lift[-1])
        rest = plan_fold_rest(ik, pts[-1], g.target, g.along, f, run.s, up[-1], inward)   # only that it reaches
        from hardware.gripper import FINGER_THICK, FIXED_FACE

        finger = xy + np.asarray(g.along, float) * (FIXED_FACE + FINGER_THICK / 2)   # the fixed finger's middle
        plans[arm] = {"above": above, "line": line, "lift": lift, "up": up, "peak": pts[-1], "rest": rest,
                      "out": out, "inward": inward, "finger": finger}
    return plans


def placed_at(target_corner, along, f):
    """Where the held corner is put down: the far corner, fold.place_back [m] back along the side edge towards the
    corner it came from (the folds overshot the far corner a little: 2026-11-24)."""
    return np.asarray(target_corner, float) - np.asarray(along, float) * float(f.get("place_back", 0.0))


def plan_fold_rest(ik, peak, target_corner, along, f, s, seed, inward=None):
    """From the peak onto the (re-detected) far corner: the bell's falling part (path "lift": a straight line from
    the top) to place_above over it, the line
    straight down (2 mm steps) to press_max under the expected contact, and the lift after."""
    out = fixed_direction(along, f)
    xy = grip_tcp(placed_at(target_corner, along, f), along, f, inward)
    # (f "_quick_reach": only from the pose before and the remembered ones, not the ~24 other starts: a fraction of
    # a second where the full search takes many; fast_fold.plan_quarter uses it to find how far the arm reaches)
    probe = ik.solve(np.array([xy[0], xy[1], contact_height(s) + float(f["place_above"])]), out, seed,
                     quick=bool(f.get("_quick_reach", False)))
    if probe is None:
        raise RuntimeError(f"{ik.arm}: the far corner ({target_corner[0]:.3f}, {target_corner[1]:.3f}) is out of reach")
    z_c = contact_height(s, ik.tilt(probe))
    end = np.array([xy[0], xy[1], z_c + float(f["place_above"])])
    peak = np.asarray(peak, float)

    def line_points():                               # from the top straight down onto the far corner (a line)
        n = max(2, int(math.ceil(np.linalg.norm(end - peak) / float(f["step"]))) + 1)
        return peak[None, :] + (end - peak)[None, :] * np.linspace(0.0, 1.0, n)[:, None]

    def fillet_points():
        """Level away from the top, then round the corner and straight down onto the far edge: the 90 deg corner
        between "across at the top's height" and "straight down" rounded off like a fillet. fold2.fillet_radius [m]:
        the rounding's radius; null: as big as fits (one quarter arc from the top to the far edge, level where it
        leaves the top, plumb where it arrives)."""
        across, drop = end[:2] - peak[:2], float(peak[2] - end[2])
        far = float(np.linalg.norm(across))
        if far < 1e-6 or drop <= 1e-6:
            return line_points()
        u = across / far
        radius = f.get("fillet_radius")
        ra, rz = (far, drop) if radius is None else (min(float(radius), far), min(float(radius), drop))
        step = float(f["step"])
        pts = [peak.copy()]
        for d in np.arange(step, far - ra + 1e-9, step):                    # level, at the top's height
            pts.append(np.array([*(peak[:2] + u * d), peak[2]]))
        start = peak[:2] + u * (far - ra)
        n = max(2, int(math.ceil((math.pi / 2) * max(ra, rz) / step)))
        for t in np.linspace(0.0, math.pi / 2, n + 1)[1:]:                  # the rounded corner
            pts.append(np.array([*(start + u * ra * math.sin(t)), peak[2] - rz * (1.0 - math.cos(t))]))
        for z in np.arange(peak[2] - rz - step, end[2] + 1e-9, -step):      # plumb, onto the far edge
            pts.append(np.array([end[0], end[1], z]))
        pts.append(end.copy())
        return np.array(pts)

    path = str(f.get("path", "arch"))
    if path == "fillet":
        ways = [("fillet", fillet_points), ("line", line_points)]           # the line where the fillet is out of reach
    elif path == "lift":
        ways = [("line", line_points)]
    else:
        ways = [("arch", lambda: second_half(peak, end, float(f["arch_height"]), float(f["arch_peak"]),
                                             float(f["arch_width"]), float(f["step"])))]
    error = None
    for name, points in ways:
        pts = points()
        try:
            if f.get("_quick_reach", False):
                # only "does the arm get there": every pose from the one before, no wide search where there is none
                # (the caller plans it again in full once it knows how far the arm reaches)
                q, down, line = np.asarray(seed, float), [], []
                for into, some in ((down, pts[1:]), (line, [np.array([xy[0], xy[1], z]) for z in
                                                            np.arange(end[2], z_c - float(f["press_max"]) - 1e-9, -0.002)])):
                    for point in some:
                        q = ik.solve(point, out, q, quick=True)
                        if q is None:
                            raise RuntimeError(f"{ik.arm}: no pose at {np.round(point, 3)} (out of reach?)")
                        into.append(q)
                return {"down": down, "line": line, "lift": [line[0]], "points": pts, "path": name}
            down = ik.path(pts[1:], out, seed)
            line = line_down(ik, xy, end[2], z_c - float(f["press_max"]), 0.002, out, down[-1])
            break
        except RuntimeError as failed:
            error = failed
    else:
        raise error
    # after the release STRAIGHT UP, in 1 cm steps from the table (each pose from the one before): one pose at the
    # top was reached with every joint turning at its own rate, the open jaws swinging sideways through the cloth
    # just put down (2026-11-26)
    lift, q_up = [], line[min(len(line) - 1, int(round(float(f["place_above"]) / 0.002)))]
    for rise in np.arange(0.01, float(f["lift"]) + 1e-9, 0.01):
        q_next = ik.solve(np.array([xy[0], xy[1], z_c + float(rise)]), out, q_up)
        if q_next is None or float(np.max(np.abs(np.degrees(np.asarray(q_next) - np.asarray(q_up))))) > 20.0:
            break
        lift.append(q_next)
        q_up = q_next
    if not lift:                                     # (as before: the one pose at the top)
        lift = ik.path([np.array([xy[0], xy[1], z_c + float(f["lift"])])], out, line[0])
    return {"down": down, "line": line, "lift": lift, "points": pts, "path": name}


def fold_step(run, name):
    """Fold the cloth in half once with both arms (fold1 / fold2): see the module's notes."""
    from hardware.gripper import GRIP_CURRENT_MA, close_gripper_with_current_feedback

    s = run.s
    f = fold_settings(s, name)
    cloth = run.static_cloth(f"{name}: the corners")      # the first detection: fixed, the grip points with it
    grips = choose_corners(cloth.corners_table)
    if name == "fold1":
        # fold1 takes the two near corners of the flat cloth (~300 mm apart): much closer, it is not lying flat
        a, b = (np.asarray(g.corner, float) for g in grips.values())
        near = float(np.linalg.norm(a - b))
        if near < float(f["min_near_edge"]):
            run.results.append((name, f"not flat: its near corners are {near * 1000:.0f} mm apart"))
            run.log(f"  {name}: the near corners are {near * 1000:.0f} mm apart, less than fold1.min_near_edge "
                    f"{float(f['min_near_edge']) * 1000:.0f} mm: the cloth is not lying flat (crumpled?): not folding")
            return False
    if name == "fold2":
        # fold2 takes the narrow side's two corners (~150 mm apart) to the far ones; with the long side towards the
        # arms (the turn did not happen) it would fold the cloth along its long edge again
        a, b = (np.asarray(g.corner, float) for g in grips.values())
        near = float(np.linalg.norm(a - b))
        if near > float(f["max_near_edge"]):
            run.results.append((name, f"not turned: the edge towards the arms is {near * 1000:.0f} mm (the long side)"))
            run.log(f"  {name}: the edge towards the arms is {near * 1000:.0f} mm, longer than fold2.max_near_edge "
                    f"{float(f['max_near_edge']) * 1000:.0f} mm: the cloth was not turned, fold2 would fold it the wrong "
                    f"way: not folding")
            return False
    # the corners come from the segmented region (fold_half.pick_cloth / segmented_quad), not a fitted rectangle
    fitted = getattr(cloth, "fitted_corners_table", None)
    if fitted is not None:
        moved = max(float(np.min(np.linalg.norm(fitted - c, axis=1))) for c in np.asarray(cloth.corners_table))
        run.log(f"  {name}: corners from the segmented region (the fitted rectangle's were up to "
                f"{moved * 1000:.0f} mm away: not used)")
    for arm, g in grips.items():
        run.log(f"  {arm}: corner ({g.corner[0]:.3f}, {g.corner[1]:.3f}) -> ({g.target[0]:.3f}, {g.target[1]:.3f})")
    try:
        plans = plan_fold(run, grips, f, np.asarray(cloth.corners_table, float).mean(axis=0))
    except RuntimeError as error:
        run.results.append((name, f"cannot plan: {error}"))
        run.log(f"  {name}: cannot plan the fold ({error})")
        return False
    run.show_target(None)
    with run.lock:
        run.shared["grips"] = grips
        run.shared["targets"] = {a: g.target for a, g in grips.items()}
        run.shared["fingers"] = {a: plans[a]["finger"] for a in plans}
        run.shared["fixed_view"] = run.seen_view          # the points drawn as they were seen: they do not move
    for arm, p in plans.items():
        ik = run.iks[arm]
        run.views.add_path(arm, [ik.frame(q)[0] for q in [*p["up"], *p["rest"]["down"]]])
    barrier = threading.Barrier(len(grips))
    errors = []
    open_cmd = float(f["open_cmd"])

    def job(arm):
        try:
            p, ik, robot = plans[arm], run.iks[arm], run.robots[arm]
            run.step(arm, f"{name}: over the corner, wrist turned, gripper open")
            run.touched()
            follow(run, arm, p["above"], open_cmd, precise=False)
            run.step(arm, f"{name}: fixed finger onto the corner (current)")
            pressed, _, _ = touch(run, arm, p["line"], float(f["press_depth"]), 0.002, label=f"{name} grip",
                                  expected=int(round(float(f["approach_height"]) / 0.002)))
            time.sleep(float(f["press_dwell"]))              # pressed into the cloth and still before closing
            barrier.wait()
            run.step(arm, f"{name}: closing (current)")
            trace, started = [], time.monotonic()
            ok, *_ = close_gripper_with_current_feedback(robot, 0.0, GRIP_CURRENT_MA, 3, 3.0, stall_readings=5,
                                                         empty_below=2.0, close_speed=float(f["close_speed"]),
                                                         trace=trace)
            time.sleep(float(f["grip_dwell"]))               # the grip settles before anything moves
            for t, pos, ma in trace:
                run.currents.add(arm, "grip", {"gripper": ma}, GRIP_CURRENT_MA, at=started + t)
            run.currents.event(arm, "gripped" if ok else "grip: nothing")
            run.moved(arm, pressed, 0.0)
            barrier.wait()
            run.step(arm, f"{name}: straight up {float(f['lift_first']) * 100:.0f} cm, slowly")
            follow(run, arm, p["lift"], None, speed=float(f["lift_speed"]))
            run.step(arm, f"{name}: up the arch")
            follow(run, arm, p["up"], None, speed=float(f["speed"]))
            # at the peak both arms stop and one looks again: the far corners are taken from the cloth's SEGMENTED
            # outline in that look (the mask's corners, not a rectangle fitted or completed from the known size),
            # and the rest is planned again from the peak: one move down the arch's falling side to them
            barrier.wait()
            if arm == sorted(grips)[0]:
                run.step(arm, f"{name}: at the peak, looking again")
                time.sleep(float(f["pause"]))
                try:
                    seen = run.look(f"{name}: the far corners (at the peak)")
                    view = run.seen_view
                    run.log(f"  {name}: the segmented outline's corners at the peak: "
                            + ", ".join(f"({c[0]:.3f}, {c[1]:.3f})" for c in outline_corners(seen, view)))
                    held = [np.asarray(plans[a]["peak"], float)[:2] for a in plans]   # the carried corners
                    taken = []
                    for a, g in grips.items():
                        old = np.asarray(g.target, float)
                        new, found = retarget(old, seen, held=held, window=float(f["peak_window"]), view=view,
                                              held_radius=float(f["held_radius"]), taken=taken)
                        if found:
                            taken.append(new)
                        with run.lock:
                            run.shared["targets"][a] = new
                        if found:
                            run.log(f"  {a}: far corner from the outline at the peak ({new[0]:.3f}, {new[1]:.3f}), "
                                    f"{np.linalg.norm(new - old) * 1000:.0f} mm from the first look")
                        else:
                            run.log(f"  {a}: WARNING no outline corner within {float(f['peak_window']) * 100:.0f} cm "
                                    f"of the first look's far corner ({old[0]:.3f}, {old[1]:.3f}): going there")
                    run.save_look(f"{name}_peak", seen, {a: run.shared["targets"][a] for a in grips})
                except RuntimeError as error:
                    run.log(f"  {name}: WARNING {error}: the first look's far corners kept")
            else:
                run.step(arm, f"{name}: at the peak")
            barrier.wait()
            with run.lock:
                target = np.asarray(run.shared["targets"][arm], float)
            here_q, here_xyz = p["up"][-1], np.asarray(p["peak"], float)
            try:
                rest = plan_fold_rest(ik, here_xyz, target, grips[arm].along, f, s, here_q, p["inward"])
            except RuntimeError as error:                # the corner detected is out of reach: the first look's
                run.log(f"  {arm}: {error}; going to the first look's far corner")
                rest = p["rest"]
            run.views.add_path(arm, [ik.frame(q)[0] for q in rest["down"]])
            run.step(arm, f"{name}: down onto the far corner (one move)")
            follow(run, arm, rest["down"], None, speed=float(f["speed"]))
            barrier.wait()                                   # both over their far corners: touch down together
            run.step(arm, f"{name}: touching the far corner (current)")
            placed, _, _ = touch(run, arm, rest["line"], float(f["press_depth"]), 0.002, label=f"{name} place",
                                 expected=int(round(float(f["place_above"]) / 0.002)))
            barrier.wait()
            run.step(arm, f"{name}: opening gently")
            for k in range(1, 11):
                send_pose(robot, placed, open_cmd * k / 10)
                time.sleep(float(f["open_time"]) / 10)
            run.moved(arm, placed, open_cmd)
            run.currents.event(arm, "released")
            barrier.wait()
            run.step(arm, f"{name}: lift, home")
            follow(run, arm, rest["lift"], open_cmd, precise=False)
            home(run, arm)
            run.step(arm, "waiting")
        except threading.BrokenBarrierError:
            run.step(arm, "stopped: the other arm stopped")
        except StopRequested:
            run.step(arm, "stopped (q)")
            barrier.abort()
        except Exception as error:                   # noqa: BLE001
            import traceback

            run.log(traceback.format_exc())
            errors.append(error)
            run.step(arm, f"ERROR: {type(error).__name__}: {error}"[:80])
            barrier.abort()

    threads = [threading.Thread(target=job, args=(arm,), name=f"{name}-{arm}") for arm in grips]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with run.lock:
        run.shared["grips"] = {}
        run.shared["targets"] = {}
        run.shared["fingers"] = {}
        run.shared["fixed_view"] = None
    run.check()
    if errors:
        run.results.append((name, f"error: {errors[0]}"))
        return False
    want = "half" if name == "fold1" else "quarter"
    # folded, the cloth lies over its far half: the next look follows it there (3/4 of the way to the far corners)
    near = np.mean([np.asarray(g.corner, float) for g in grips.values()], axis=0)
    far = np.mean([np.asarray(g.target, float) for g in grips.values()], axis=0)
    run.target_xy = near + 0.75 * (far - near)
    cloth = run.look(f"{name}: the result")
    verdict = "as wanted" if cloth.state == want else f"NOT {want}"
    if max(cloth.size_mm) > float(s["drag"]["merged_factor"]) * 1000.0 * float(s["cloth"]["side"]):
        verdict += ": bigger than one cloth, it touches another one (seen as one: pull them apart)"
    run.results.append((name, f"{cloth.state} {cloth.size_mm[0]:.0f} x {cloth.size_mm[1]:.0f} mm ({verdict})"))
    return cloth.state == want


# ---------------------------------------------------------------------------------------------- the whole round
def corners_step(run, name="fold1"):
    """Each arm goes to its corner as the fold would (the wrist turned, the gripper open, the fixed finger over the
    corner) and stops fold.corner_hover over the cloth: no touch, no grip, no move after. It stays until q (then
    both arms go home). For checking where the grip lands."""
    f = fold_settings(run.s, name)
    cloth = run.static_cloth("corners only: the corners")
    grips = choose_corners(cloth.corners_table)
    centre = np.asarray(cloth.corners_table, float).mean(axis=0)
    plans = plan_fold(run, grips, f, centre)
    with run.lock:
        run.shared["grips"] = grips
        run.shared["targets"] = {}
        run.shared["fingers"] = {a: plans[a]["finger"] for a in plans}
        run.shared["fixed_view"] = run.seen_view          # the points drawn as they were seen: they do not move
    hover = float(f["corner_hover"])
    stop = int(round((float(f["approach_height"]) - hover) / 0.002))
    open_cmd = float(f["open_cmd"])
    errors = []

    def job(arm):
        try:
            g, p = grips[arm], plans[arm]
            from hardware.gripper import FINGER_THICK, FIXED_FACE

            fixed = grip_tcp(g.corner, g.along, f, p["inward"]) + g.along * (FIXED_FACE + FINGER_THICK / 2)
            run.log(f"  {arm}: corner seen ({g.corner[0]:.3f}, {g.corner[1]:.3f}); the fixed finger planned at "
                    f"({fixed[0]:.3f}, {fixed[1]:.3f}): {float(f['inset']) * 100:.1f} cm in along the edge, "
                    f"{float(f['inset_across']) * 100:.1f} cm in from it")
            run.step(arm, "corners only: over the corner, wrist turned, gripper open")
            follow(run, arm, p["above"], open_cmd, precise=False)
            run.step(arm, f"corners only: down to {hover * 1000:.0f} mm over the cloth")
            follow(run, arm, p["line"][:max(1, stop + 1)], None, speed=8.0)
            run.step(arm, "ON THE CORNER: look where the fixed finger is; q sends both arms home")
            while True:
                run.check()
                time.sleep(0.1)
        except StopRequested:
            pass
        except Exception as error:                   # noqa: BLE001
            errors.append(error)
            run.step(arm, f"ERROR: {type(error).__name__}: {error}"[:80])

    threads = [threading.Thread(target=job, args=(arm,), name=f"corners-{arm}") for arm in grips]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(str(errors[0]))
    run.check()


def _square(centre, half):
    """A square footprint (TABLE xy, 4 x 2, float32 mm) around centre with half-side `half` [m]."""
    cx, cy = (float(v) for v in centre)
    return (np.array([[cx - half, cy - half], [cx + half, cy - half], [cx + half, cy + half],
                      [cx - half, cy + half]]) * 1000.0).astype(np.float32)


def _overlap_mm2(a, b):
    """The area two convex footprints (float32 mm) share [mm^2]."""
    import cv2

    area, _ = cv2.intersectConvexConvex(cv2.convexHull(a), cv2.convexHull(b))
    return float(area)


def other_footprints(run, centre, parked_too=True, moved=None, grow=None):
    """[(footprint float32 mm, parked?)] of every cloth in the last look but the one at `centre` (TABLE xy): its
    segmented corners' outline, grown by park.gap (or `grow` [m]; negative: shrunk); a cloth near a parked spot
    counts as parked. moved: (xy, offset) the cloth at xy counted as if moved by offset (TABLE m; make_room trying
    where to push a cloth)."""
    p = run.s["park"]
    gap = float(p["gap"]) if grow is None else float(grow)
    res = run.last_result
    out = []
    for c in (res.cloths if res is not None else []):
        xy = cloth_xy(c)
        if float(np.linalg.norm(xy - np.asarray(centre, float))) < 0.05:
            continue                                         # the cloth being moved
        parked = any(float(np.linalg.norm(xy - np.asarray(q, float))) < float(p["exclude_radius"]) for q in run.parked)
        if parked and not parked_too:
            continue
        poly = np.asarray(c.corners_table, float)
        if moved is not None and float(np.linalg.norm(xy - np.asarray(moved[0], float))) < 0.05:
            poly = poly + np.asarray(moved[1], float)
        mid = poly.mean(axis=0)
        grown = mid + (poly - mid) * (1.0 + gap / max(float(np.max(np.linalg.norm(poly - mid, axis=1))), 1e-6))
        out.append(((grown * 1000.0).astype(np.float32), parked))
    return out


def path_clear(run, pose, goal, half, moved=None):
    """Whether the cloth at `pose` can be dragged to `goal` (a square of half-side `half`) without running into a
    cloth still to be folded: the spot touches none (each grown by park.gap), and the strip it is dragged along (the
    hull of where it is and where it goes) at most slides park.path_graze [m] over one's edge (each shrunk by it).
    Parked (folded) cloths do not block the strip."""
    here = _square(pose.centre, half)
    there = _square(goal, half)
    strip = np.concatenate([here, there])
    for foot, parked in other_footprints(run, pose.centre, moved=moved):
        if not parked and _overlap_mm2(foot, there) > 100.0:
            return False
    graze = -float(run.s["park"].get("path_graze", 0.0))
    for foot, parked in other_footprints(run, pose.centre, moved=moved, grow=graze):
        if not parked and _overlap_mm2(foot, strip) > 100.0:
            return False
    return True


def park_route(run, pose, slot, half, moved=None):
    """[waypoints] to drag the cloth at `pose` to `slot` without crossing another cloth still to be folded: [slot]
    straight there, else [via, slot]: first straight towards (or away from) the arms to the slot's x, where it stays
    within its own lane, then sideways into the slot (a quarter walked out of the zone into a corner). None when
    neither is clear."""
    from games.cloth_folding.drag import Pose

    if path_clear(run, pose, slot, half, moved=moved):
        return [np.asarray(slot, float)]
    via = np.array([float(slot[0]), float(pose.centre[1])])
    if path_clear(run, pose, via, half, moved=moved) and \
            path_clear(run, Pose(via, pose.angle, pose.size), slot, half, moved=moved):
        return [via, np.asarray(slot, float)]
    return None


def target_rectangle(s):
    """(x lo, x hi, y lo, y hi) TABLE [m]: the inside of the black tape, the round's target zone for the folded cloths
    (rules 5.8.1.109: completely within the boundary): the tape's centre line rectangle less half the tape's width."""
    from perception.cloth.settings import tape_centre_table

    cx, cy = tape_centre_table(s)
    along_y, along_x = (float(v) for v in s["tape"]["size"])
    w = float(s["tape"].get("width", 0.0)) / 2
    return cx - along_x / 2 + w, cx + along_x / 2 - w, cy - along_y / 2 + w, cy + along_y / 2 - w


def half_extent(pose):
    """(half along x, half along y) [m] of a cloth lying as `pose` (its corners from its centre)."""
    c = pose.corners() - np.asarray(pose.centre, float)
    return float(np.max(np.abs(c[:, 0]))), float(np.max(np.abs(c[:, 1])))


def inside_target(s, corners, margin=0.0):
    """Whether every corner (TABLE xy) lies inside the tape rectangle by at least `margin` [m]."""
    x0, x1, y0, y1 = target_rectangle(s)
    c = np.asarray(corners, float)[:, :2]
    return bool(((c[:, 0] >= x0 + margin) & (c[:, 0] <= x1 - margin)
                 & (c[:, 1] >= y0 + margin) & (c[:, 1] <= y1 - margin)).all())


def park_spots(run, arm, pose=None):
    """Where a folded cloth (lying as `pose`, its turn kept) may go on `arm`'s side, in order: its whole outline at
    least park.inside_margin inside the tape (the target zone), except on the near side, where it may lie
    park.near_overhang over the tape towards the arms (set aside for now, rules v0.8 5.8.1.120; pulled fully in at
    the end: tidy_parked), park.zone_gap clear of the folding square, within park.reach of that arm's base; every
    park.step, nearest park.corner first (mirrored in y for blue)."""
    from core import arms as arm_config

    s, p = run.s, run.s["park"]
    sign = 1.0 if arm == "follower_pink" else -1.0
    hx, hy = half_extent(pose) if pose is not None else (0.08, 0.08)
    x0, x1, y0, y1 = target_rectangle(s)
    m, step, gap = float(p["inside_margin"]), float(p["step"]), float(p["zone_gap"])
    side, z = float(s["cloth"]["side"]), s["zone"]
    zx0 = min(float(z["near_x"]), float(z.get("turned_near_x", z["near_x"])))
    zx1, zy = float(z["near_x"]) + side, float(z["y"])
    b = arm_config.base(arm)
    base = np.array([b["x"], b["y"]])
    lo, hi = (float(v) for v in p["reach"])
    spots = []
    near_over = float(p.get("near_overhang", 0.0))
    for x in np.arange(x0 + m + hx - near_over, x1 - m - hx + 1e-9, step):
        for y in np.arange(y0 + m + hy, y1 - m - hy + 1e-9, step):
            if sign * y <= 0:
                continue                                   # the other arm's side
            clear = (abs(y - zy) - hy >= side / 2 + gap) or (x - hx >= zx1 + gap) or (x + hx <= zx0 - gap)
            r = float(np.linalg.norm(np.array([x, y]) - base))
            if clear and lo <= r <= hi:
                spots.append(np.array([x, y]))
    corner = np.array([float(p["corner"][0]), sign * float(p["corner"][1])])
    return sorted(spots, key=lambda q: float(np.linalg.norm(q - corner)))


def park_slots(run, pose, moved=None):
    """[(arm, slot xy)] for parking the folded cloth (at `pose`) beside the zone, best first: the arm nearer the
    cloth first, its spots in order (park_spots: the corner in front of it first), then the other arm's side. A spot
    is used only when the folded cloth there (its square grown by park.gap) touches no other cloth, and the drag
    there does not cross a cloth still to be folded (path_clear). After them: spots where only parked (folded)
    cloths lie (it is put on that pile), never onto a cloth still to be folded. moved: as other_footprints."""
    from core import arms as arm_config

    half = max(float(v) for v in pose.size) / 2

    def base(arm):
        b = arm_config.base(arm)
        return np.array([b["x"], b["y"]])

    order = sorted(("follower_pink", "follower_blue"), key=lambda a: float(np.linalg.norm(base(a) - pose.centre)))
    free, piles = [], []
    others = other_footprints(run, pose.centre, moved=moved)
    for arm in order:
        for slot in park_spots(run, arm, pose):
            there = _square(slot, half)
            touching = [parked for foot, parked in others if _overlap_mm2(foot, there) > 100.0]
            if park_route(run, pose, slot, half, moved=moved) is None:
                continue
            if not touching:
                free.append((arm, slot))
            elif all(touching) and run.s["park"].get("allow_pile", False):
                piles.append((arm, slot))
    return free + piles


def park_slot(run, pose):
    """The first of park_slots (arm, slot xy), or None when none is left."""
    slots = park_slots(run, pose)
    return slots[0] if slots else None


def make_room(run, pose, name):
    """No corner spot is free for the folded cloth at `pose`: push one cloth still to be folded further from the
    arms (+x, "down" in the camera picture) so a corner frees up. For each such cloth the smallest push (every
    park.make_room.step up to max_shift [m]) after which park_slots finds a spot is worked out on the last look,
    before anything moves, never onto another cloth; the cloth needing the smallest push goes first, aimed `extra`
    further, dragged by the arm on its side (at most max_drags drags, until within `tolerance`). Its centre stays at
    most max_out [m] past the tape's inner far edge less half a cloth (an unfolded cloth may lie partly over the
    tape: it is dragged into the zone later). True when a cloth was dragged (park_step then looks again)."""
    from games.cloth_folding.drag import Pose

    s, p = run.s, run.s["park"]
    m = {"step": 0.02, "max_shift": 0.25, "max_out": 0.10, "extra": 0.02, "tolerance": 0.02, "max_drags": 4,
         **(p.get("make_room") or {})}
    res = run.last_result
    if res is None:
        return False
    _, x1, _, _ = target_rectangle(s)
    r = float(p["exclude_radius"])
    plans = []                                       # (push [m], cloth xy, goal xy)
    for c in res.cloths:
        xy = cloth_xy(c)
        if float(np.linalg.norm(xy - pose.centre)) < 0.05 or c.state == "quarter":
            continue                                   # the folded cloth itself, or another folded one
        if any(float(np.linalg.norm(xy - np.asarray(q, float))) < r for q in run.parked):
            continue
        bpose = pose_from_corners(c.corners_table)
        bhx, _ = half_extent(bpose)
        x_max = x1 + float(m["max_out"]) - bhx
        bhalf = max(float(v) for v in bpose.size) / 2
        # the cloths it must not be pushed onto: every other one but the folded cloth being parked
        others = [foot for foot, _ in other_footprints(run, xy)
                  if float(np.linalg.norm(foot.mean(axis=0) / 1000.0 - pose.centre)) >= 0.05]

        def lands_clear(goal):
            return not any(_overlap_mm2(foot, _square(goal, bhalf)) > 100.0 for foot in others)

        for dx in np.arange(float(m["step"]), float(m["max_shift"]) + 1e-9, float(m["step"])):
            goal = xy + np.array([dx, 0.0])
            if goal[0] > x_max:
                break
            if not lands_clear(goal) or not park_slots(run, pose, moved=(xy, (dx, 0.0))):
                continue
            further = xy + np.array([min(dx + float(m["extra"]), x_max - xy[0]), 0.0])
            plans.append((float(dx), xy, further if lands_clear(further) else goal, c.colour))
            break
    if not plans:
        run.log(f"  {name}: no push of a big cloth (up to {float(m['max_shift']) * 1000:.0f} mm away from the arms) "
                f"frees a corner")
        return False
    folded_colour = run.colour
    for dx, xy, goal, colour in sorted(plans, key=lambda q: q[0]):
        arm = "follower_pink" if xy[1] >= 0 else "follower_blue"
        run.log(f"  {name}: no corner free for the folded cloth: pushing the cloth at ({xy[0]:.2f}, {xy[1]:.2f}) "
                f"{(goal[0] - xy[0]) * 1000:.0f} mm further from the arms (at least {dx * 1000:.0f} mm needed), to "
                f"({goal[0]:.2f}, {goal[1]:.2f}), with {arm}")
        run.follow(xy, colour)
        before = len(run.results)
        try:
            drag_step(run, f"{name}: make room", target_for=lambda pz, g=goal: Pose(g.copy(), pz.angle, pz.size),
                      arms=(arm,), tolerance=(float(m["tolerance"]), 180.0), limit=int(m["max_drags"]))
            dragged = not any("no reachable drag" in text for _, text in run.results[before:])
        except RuntimeError as error:
            dragged = False
            run.log(f"  {name}: could not push it: {error}")
        run.follow(pose.centre, folded_colour)                    # back to the folded cloth
        if dragged:
            return True                                # moved (maybe not all the way): park_step looks again
    return False


def park_step(run, name="place"):
    """Push the folded cloth out of the folding zone into a corner, so the next cloth can be folded there: the spots
    of park_slots in turn (the arm nearer it first) until one is reached; the slot is remembered (that cloth is not
    taken again). False when none could be reached (the cloth is left, remembered as skipped)."""
    from games.cloth_folding.drag import Pose

    p = run.s["park"]
    cloth = run.look(f"{name}: the folded cloth")
    pose = pose_from_corners(cloth.corners_table)
    slots = park_slots(run, pose)
    tries = int((p.get("make_room") or {}).get("tries", 3))
    for k in range(tries):                       # no corner free: push a big cloth away, again from where it is now
        if slots or not make_room(run, pose, name):
            break
        cloth = run.look(f"{name}: the folded cloth, after making room ({k + 1})")
        pose = pose_from_corners(cloth.corners_table)
        slots = park_slots(run, pose)
    if not slots:
        blockers = [cloth_xy(c) for c in (run.last_result.cloths if run.last_result is not None else [])
                    if float(np.linalg.norm(cloth_xy(c) - pose.centre)) >= 0.05
                    and not any(float(np.linalg.norm(cloth_xy(c) - np.asarray(q, float)))
                                < float(p["exclude_radius"]) for q in run.parked)]
        where = ", ".join(f"({b[0]:.2f}, {b[1]:.2f})" for b in blockers) or "none seen"
        run.results.append((name, NO_FREE_SPOT))
        run.log(f"  {name}: WARNING no spot beside the zone is free: every corner spot, or the way there, is taken by a "
                f"cloth still to be folded (at {where}); the folded cloth stays where it is")
        run.skipped.append(pose.centre.copy())
        return False

    def to(sl, a):
        """Drag it to slot sl with arm a, along park_route (first towards the arms, then sideways, when going
        straight would cross another cloth). After a drag the folded cloth can be hard to see on its own (in the
        corner, partly under the arm at home, next to another cloth): then it counts as parked there."""
        try:
            here = pose_from_corners(run.look(f"{name}: the folded cloth").corners_table) if run.seen is None else \
                pose_from_corners(run.seen.corners_table)
            route = park_route(run, here, sl, max(float(v) for v in here.size) / 2) or [sl]
            for i, point in enumerate(route):
                last = i == len(route) - 1
                if not last:
                    run.log(f"  {name}: first to ({point[0]:.2f}, {point[1]:.2f}) (towards the arms, in its own lane), "
                            f"then sideways into the spot")
                ok = drag_step(run, name, target_for=lambda pz, g=point: Pose(g.copy(), pz.angle, pz.size), arms=(a,),
                               tolerance=(float(p["tolerance_m"]) * (1.0 if last else 1.5), 180.0))
                if not ok:
                    return False
            return True
        except RuntimeError as error:
            expected = None if run.target_xy is None else np.asarray(run.target_xy, float).reshape(-1, 2)[0]
            if expected is not None and float(np.linalg.norm(expected - sl)) < 0.03:     # the drag's planned end
                run.log(f"  {name}: WARNING after the drag the folded cloth is not seen on its own ({error}): "
                        f"counted as parked at ({sl[0]:.2f}, {sl[1]:.2f})")
                run.results.append((name, f"parked at ({sl[0]:.2f}, {sl[1]:.2f}) (not seen on its own after)"))
                return True
            raise

    # each spot in turn (best first) until a drag there can be planned and gets it there; a spot no drag reaches
    # costs nothing (nothing moves), park.max_slots at most
    ok, slot = False, None
    for arm, sl in slots[:int(p.get("max_slots", 8))]:
        run.log(f"  {name}: to ({sl[0]:.2f}, {sl[1]:.2f}) with {arm} (clear of the other cloths)")
        if to(sl, arm):
            ok, slot = True, sl
            break
        run.check()
    if not ok:
        run.log(f"  {name}: WARNING the folded cloth could not be parked: left where it is")
        run.skipped.append(pose.centre.copy())
        return False
    run.parked.append(slot.copy())
    seen = run.seen
    if ok and seen is not None:
        if inside_target(run.s, seen.corners_table):
            run.log(f"  {name}: the folded cloth is completely inside the tape (the target zone)")
        else:
            run.log(f"  {name}: WARNING the folded cloth is not completely inside the tape (the target zone)")
            run.results.append((name, "parked, but not completely inside the tape"))
    return ok


def clear_zone(run):
    """Before a cloth is dragged into the folding zone: every other cloth in or near the zone (the zone's square
    grown by park.zone_margin; not a parked one) is pushed out to the side it is on (y), just clear of the zone
    (partly over the tape there is fine), by the arm on that side. Then the cloth being worked on is followed
    again. A cloth that cannot be moved is left (logged)."""
    import cv2

    from core import arms as arm_config
    from games.cloth_folding.drag import Pose
    from games.cloth_folding.fold_half import cloth_xy as centre_of

    s, p = run.s, run.s["park"]
    side = float(s["cloth"]["side"])
    margin = float(p["zone_margin"])
    run.look("clear the zone: what is on the table")
    working = np.asarray(run.target_xy, float).reshape(-1, 2)[0].copy()
    working_colour = run.colour
    zone = target_pose("zone", (side, side), s)
    half = side / 2 + margin
    zc = zone.centre
    zone_poly = np.array([[zc[0] - half, zc[1] - half], [zc[0] + half, zc[1] - half],
                          [zc[0] + half, zc[1] + half], [zc[0] - half, zc[1] + half]], np.float32)
    res = run.last_result
    in_way = []
    for c in res.cloths:
        xy = centre_of(c)
        if float(np.linalg.norm(xy - working)) < 0.05:
            continue                                   # the cloth being worked on
        if any(float(np.linalg.norm(xy - np.asarray(q, float))) < float(p["exclude_radius"]) for q in run.parked):
            continue                                   # a folded one, parked
        poly = np.asarray(c.corners_table, np.float32)
        area, _ = cv2.intersectConvexConvex(zone_poly, cv2.convexHull(poly))
        if area > 1e-4:                                # more than 1 cm^2 inside the zone (grown)
            in_way.append((c, xy))
    for c, xy in in_way:
        size = max(float(v) for v in pose_from_corners(c.corners_table).size)
        sign = 1.0 if xy[1] >= zc[1] else -1.0         # the side it is on
        arm = "follower_pink" if sign > 0 else "follower_blue"
        x = float(np.clip(xy[0], *p["clear_x"]))
        goal = np.array([x, zc[1] + sign * (side / 2 + margin + size / 2)])
        if not path_clear(run, pose_from_corners(c.corners_table), goal, size / 2):
            run.log(f"  clear the zone: the cloth at ({xy[0]:.3f}, {xy[1]:.3f}) is in the way, but another cloth is "
                    f"where it would go: left there")
            continue
        run.log(f"  clear the zone: the cloth at ({xy[0]:.3f}, {xy[1]:.3f}) is in the way: {arm} pushes it to "
                f"({goal[0]:.3f}, {goal[1]:.3f})")
        run.follow(xy, c.colour)
        try:
            ok = drag_step(run, "clear", target_for=lambda pz, g=goal: Pose(g.copy(), pz.angle, pz.size),
                           arms=(arm,), tolerance=(float(p["clear_tolerance"]), 180.0))
        except RuntimeError as error:
            ok = False
            run.log(f"  clear the zone: {error}")
        if not ok:
            run.log(f"  clear the zone: could not move the cloth at ({xy[0]:.3f}, {xy[1]:.3f}): left there")
    run.follow(working, working_colour)                # back to the cloth being worked on
    if in_way:
        run.results.append(("clear", f"{len(in_way)} cloth(s) pushed out of the zone"))
    return True


NO_FREE_SPOT = "no free spot beside the zone: left where it is"
RECTANGLE_STEPS = ("turn", "fold2", "place")         # a half (300 x 150) cloth: the first fold is done already


def fresh_look(run, why, wait=15.0):
    """The perception's result from a picture taken after now (the arms left out), or None within `wait` s."""
    asked = time.monotonic()
    while time.monotonic() - asked < wait:
        run.check()
        res, taken, _, _ = run.views.looker.latest()
        if res is not None and taken is not None and taken > asked:
            return segment_all(res, run.s)       # every cloth by its segmented region
        time.sleep(0.05)
    run.log(f"  look ({why}): no picture within {wait:.0f} s")
    return None


def zone_occupant(run):
    """(state, cloth) of the cloth lying in the folding zone, or None: before every cloth is started, the folding
    square (zone: near_x, cloth.side, y; grown by park.zone_margin) is checked; a cloth counts as in it when at
    least park.zone_check_overlap of its own area is inside. Several: the one most inside. A cloth that could not
    be done before (run.skipped) does not count, but a quarter always does (it must be parked). Its state is the
    perception's (shapes.size_tolerance): "quarter" 150 x 150, "half" 300 x 150, "flat" 300 x 300, "unknown"."""
    import cv2

    from games.cloth_folding.fold_half import cloth_xy as centre_of

    s, p = run.s, run.s["park"]
    side = float(s["cloth"]["side"])
    zc = target_pose("zone", (side, side), s).centre
    half = side / 2 + float(p["zone_margin"])
    zone_poly = np.array([[zc[0] - half, zc[1] - half], [zc[0] + half, zc[1] - half],
                          [zc[0] + half, zc[1] + half], [zc[0] - half, zc[1] + half]], np.float32)
    res = fresh_look(run, "what is in the folding zone")
    if res is None or not res.cloths:
        return None
    run.last_result = res
    best, best_frac = None, float(p.get("zone_check_overlap", 0.3))
    skipped_r = float(p["exclude_radius"])
    for c in res.cloths:
        if c.state != "quarter" and any(float(np.linalg.norm(centre_of(c) - np.asarray(q, float))) < skipped_r
                                        for q in run.skipped):
            continue                                   # tried before and could not be done: not again
        hull = cv2.convexHull(seen_outline(c, res.view))
        own = float(cv2.contourArea(hull))
        if own <= 0:
            continue
        inside, _ = cv2.intersectConvexConvex(zone_poly, hull)
        frac = float(inside) / own
        if frac >= best_frac:
            best, best_frac = c, frac
    if best is None:
        run.log("  zone check: the folding zone is free")
        return None
    xy = centre_of(best)
    run.log(f"  zone check: a {best.state} cloth ({best.colour}, {best.size_mm[0]:.0f} x {best.size_mm[1]:.0f} mm) "
            f"is in the folding zone at ({xy[0]:.3f}, {xy[1]:.3f}), {best_frac * 100:.0f}% of it inside")
    return best.state, best


def tidy_parked(run):
    """At the end: every folded cloth not completely inside the tape (parked over its near edge, towards the arms)
    pulled away from the arms until it is (the rules' placement points: 5.8.1.132 B), by the arm on its side."""
    res = fresh_look(run, "tidy: the folded cloths")
    if res is None:
        return
    run.last_result = res
    x0 = target_rectangle(run.s)[0]
    margin = float(run.s["park"]["inside_margin"])
    for c in res.cloths:
        if c.state != "quarter" or inside_target(run.s, c.corners_table):
            continue
        near = float(np.min(np.asarray(c.corners_table, float)[:, 0]))
        if near >= x0 + margin:
            continue                                   # out of the tape on another side: not this step's
        xy = cloth_xy(c)
        goal = xy + np.array([x0 + margin - near + 0.005, 0.0])
        arm = "follower_pink" if xy[1] >= 0 else "follower_blue"
        run.phase(f"tidy: the {c.colour} folded cloth fully into the tape")
        push_to(run, xy, goal, arm, "tidy", c.colour)
        run.check()


def run_cloths(run, stop_after=None, only=None):
    """Every cloth on the table, one after another. Before each one the folding zone is checked (zone_occupant;
    not with --only):
      - a quarter (150 x 150, folded) in it is pushed into a corner first (park_step), then the zone is checked again;
        one that cannot be moved out after park.zone_check_tries tries stops the round (nothing is folded onto it);
      - a half (300 x 150) in it is finished in rectangle mode: turn, fold2, then parked;
      - nothing (or a flat one) in it: the cloth nearest the zone's middle (not folded or parked yet) goes through
        every step (zone, fold1, turn, fold2, then parked in a corner); a half chosen there is done in rectangle
        mode too (the zone cleared, then turned into it).
    With --only or --stop-after: one cloth only."""
    one = bool(only) or stop_after is not None
    run.park_only = bool(only) and set(only) == {"place"}    # start from a cloth folded before: park it
    tries = int(run.s["park"].get("zone_check_tries", 2))
    parking = []                                      # where quarters were pushed out of the zone from (TABLE xy)
    while True:
        run.follow(None)                              # the next look picks the next cloth
        steps, clear_first = only, False
        found = None if only else zone_occupant(run)
        if found is not None and found[0] == "quarter":
            xy = cloth_xy(found[1])
            if sum(float(np.linalg.norm(xy - q)) < 0.05 for q in parking) >= tries:
                run.results.append(("zone check", "a folded cloth in the zone could not be moved out"))
                run.log(f"zone check: the folded cloth at ({xy[0]:.3f}, {xy[1]:.3f}) is still in the zone after "
                        f"{tries} tries: the round stops (move it out of the zone and start again)")
                break
            parking.append(xy.copy())
            run.phase("0. a folded cloth (quarter) in the zone: into a corner first")
            run.views.clear_paths()
            run.follow(xy, found[1].colour)
            # a cloth left where it was (a park that failed before, e.g. the round's own place step) is excluded from
            # the looks: it must be seen to be pushed out
            r = float(run.s["park"]["exclude_radius"])
            run.skipped = [q for q in run.skipped if float(np.linalg.norm(np.asarray(q, float) - xy)) >= r]
            before = len(run.results)
            try:
                park_step(run, "zone check")
            except RuntimeError as error:
                run.log(f"zone check: could not push the folded cloth out of the zone: {error}")
            if run.stop.is_set():
                break
            if any(text == NO_FREE_SPOT for _, text in run.results[before:]):
                run.results.append(("zone check", "a folded cloth in the zone: no free corner to push it to"))
                run.log("zone check: the folded cloth cannot be pushed out of the zone, every corner spot is taken by a "
                        "cloth still to be folded: the round stops (move one of them, or the folded one, and start "
                        "again)")
                break
            continue                                  # check the zone again
        if found is not None and found[0] == "half":
            run.follow(cloth_xy(found[1]), found[1].colour)
            steps = RECTANGLE_STEPS
        else:
            try:
                cloth = run.look("which cloth next")
            except RuntimeError as error:
                run.log(f"no more cloths to fold ({error})")
                break
            if not only and cloth.state == "half":    # outside the zone: clear the zone, then turn it into it
                steps, clear_first = RECTANGLE_STEPS, True
        run.cloth_no += 1
        mode = " (300 x 150: rectangle mode, turn and fold once)" if steps is RECTANGLE_STEPS else ""
        run.phase(f"cloth {run.cloth_no} at ({run.target_xy[0]:.3f}, {run.target_xy[1]:.3f}){mode}")
        before = len(run.results)
        start_xy = np.asarray(run.target_xy, float).reshape(-1, 2)[0].copy()
        if clear_first:
            clear_zone(run)
        run_all(run, stop_after, steps)
        stopped = any("stopped" in text or "cannot plan" in text or "error" in text
                      for _, text in run.results[before:])
        if one or run.stop.is_set():
            break
        if stopped:
            # this cloth could not be done: leave it (it is not taken again) and go on with the next one
            where = np.asarray(run.target_xy if run.target_xy is not None else start_xy, float).reshape(-1, 2)[0]
            run.skipped.append(where.copy())
            run.log(f"cloth {run.cloth_no}: skipped (left at ({where[0]:.3f}, {where[1]:.3f})): on with the next cloth")
            run.results.append((f"cloth {run.cloth_no}", "skipped"))
    if not one and not run.stop.is_set() and float(run.s["park"].get("near_overhang", 0.0)) > 0:
        tidy_parked(run)
    run.phase("done")
    return run.results


def run_all(run, stop_after=None, only=None, clear=True):
    """Every step in order (or only those in `only`); returns [(step, result)]. clear=False: the zone is not
    cleared of other cloths first (plan B: a neighbour lies close to it on purpose)."""
    steps = {"zone": lambda: (not clear or clear_zone(run)) and drag_step(run, "zone"), "fold1": lambda: fold_step(run, "fold1"),
             "turn": lambda: drag_step(run, "turn"), "fold2": lambda: fold_step(run, "fold2"),
             "place": lambda: park_step(run, "place")}
    titles = {"zone": "1. drag into the folding zone", "fold1": "2. fold in half (both arms)",
              "turn": "3. drag a quarter turn", "fold2": "4. fold in half again (both arms)",
              "place": "5. push it into a corner (the arm nearer it)"}
    for name in PHASES:
        if only and name not in only:
            continue
        run.phase(titles[name])
        run.views.clear_paths()
        try:
            ok = steps[name]()
            if ok is False and name in ("zone", "turn"):
                raise RuntimeError(f"{name}: {run.results[-1][1]} (out of the arms' reach?): the round stops here")
            if ok is False and name in ("fold1", "fold2"):
                run.log(f"  -> {run.results[-1][1]}")
                nxt = PHASES[PHASES.index(name) + 1:]
                raise RuntimeError(f"{name} did not fold it: the round stops here (lay the cloth as {name} should "
                                   f"have left it and go on with --only {' --only '.join(nxt)}, or retry with "
                                   f"--only {name})")
        except RuntimeError as error:
            run.results.append((name, f"stopped: {error}"))
            run.log(f"{name}: stopped: {error}")
            break
        run.log(f"  -> {run.results[-1][1] if run.results and run.results[-1][0] == name else 'done'}")
        if stop_after == name:
            break
    return run.results


# ---------------------------------------------------------------------------------------------- the rules' layout
def layout_slots(s):
    """[(x, y)] TABLE [m]: the four start spots of the rules' layout (v0.8 page 98: side by side across the table),
    left (blue side) to right."""
    from perception.cloth.settings import tape_centre_table

    L = s["layout"]
    x = float(L["x"]) if L.get("x") is not None else tape_centre_table(s)[0]
    return [np.array([x, float(y)]) for y in L["y"]]


def match_layout(s, res):
    """{slot index: cloth} for the cloths of a look lying on the layout's start spots (within layout.match)."""
    out = {}
    for i, spot in enumerate(layout_slots(s)):
        near = [c for c in res.cloths if float(np.linalg.norm(cloth_xy(c) - spot)) < float(s["layout"]["match"])]
        if near:
            out[i] = min(near, key=lambda c: float(np.linalg.norm(cloth_xy(c) - spot)))
    return out


def press_point(run, pose):
    """TABLE xy where the next drag should press (run.press: a corner of the cloth named by a plan B pull step,
    "near_outer", "near_inner", "far_outer", "far_inner" or "middle", layout.press_inset inside it), or None."""
    name = getattr(run, "press", None)
    if name is None or (isinstance(name, str) and not name):
        return None
    c = pose.corners()
    centre = np.asarray(pose.centre, float)
    if not isinstance(name, str):                         # [along, across]: 0..1 near->far edge, inner->outer edge
        along, across = (float(v) for v in name)
        xs, ys = c[:, 0], c[:, 1]
        out_sign = 1.0 if centre[1] >= 0 else -1.0
        x = xs.min() + along * (xs.max() - xs.min())
        inner, outer = (ys.min(), ys.max()) if out_sign > 0 else (ys.max(), ys.min())
        return np.array([x, inner + across * (outer - inner)])
    if name == "middle":
        return centre
    inset = float(getattr(run, "press_inset", None) or run.s["layout"].get("press_inset", 0.04))
    near, outer = name.startswith("near"), name.endswith("outer")
    out_sign = 1.0 if centre[1] >= 0 else -1.0              # outer: away from the table's middle (y = 0)
    best = min(c, key=lambda q: (q[0] if near else -q[0]) * 1.0 + (-out_sign * q[1] if outer else out_sign * q[1]))
    return best + (centre - best) / max(float(np.linalg.norm(centre - best)), 1e-9) * inset * 1.41


def seen_outline(cloth, view):
    """The cloth's outline as the camera saw it (TABLE xy, float32 n x 2): its segmented region's convex hull, else
    its (segmented) corners."""
    from games.cloth_folding.fold_half import outline_corners

    pts = outline_corners(cloth, view) if view is not None else np.zeros((0, 2))
    if len(pts) < 3:
        pts = np.asarray(cloth.corners_table, float)
    return np.asarray(pts, np.float32)


def zone_blockers(run, colour, shift=0.0, near_x=None):
    """[(colour, mm into it)] of the cloths other than `colour` lying more than layout.zone_clear [m] into the folding
    zone (its y moved by shift, its near edge at near_x) in a fresh look: a fold there would land on them."""
    import cv2

    s = run.s
    side = float(s["cloth"]["side"])
    nx = float(s["zone"]["near_x"] if near_x is None else near_x)
    zy = float(s["zone"]["y"]) + shift
    res = fresh_look(run, "is the zone clear")
    if res is None:
        return []
    run.last_result = res
    zone = np.array([[nx, zy - side / 2], [nx + side, zy - side / 2], [nx + side, zy + side / 2],
                     [nx, zy + side / 2]], np.float32)
    limit = float(s["layout"].get("zone_clear", 0.02))
    out = []
    for c in res.cloths:
        if c.colour == colour:
            continue
        hull = cv2.convexHull(seen_outline(c, res.view))
        area, inter = cv2.intersectConvexConvex(zone, hull)
        if area <= 0 or inter is None:
            continue
        pts = inter.reshape(-1, 2)
        depth = float(min(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))          # how far it reaches in [m]
        if depth > limit:
            out.append((c.colour, depth * 1000.0))
    return out


def push_to(run, xy, goal, arm, name, colour=None, drags=None):
    """Drag the cloth at xy to goal (TABLE [m], any turn) with this arm: within layout.tolerance, at most
    layout.max_drags drags. True when it got there."""
    from games.cloth_folding.drag import Pose

    L = run.s["layout"]
    run.follow(xy, colour)
    run.log(f"  {name}: ({xy[0]:.2f}, {xy[1]:.2f}) -> ({goal[0]:.2f}, {goal[1]:.2f}) with {arm}"
            + (f" (the {colour} one)" if run.colour else ""))
    try:
        return drag_step(run, name, target_for=lambda pz, g=np.asarray(goal, float): Pose(g.copy(), pz.angle, pz.size),
                         arms=(arm,), tolerance=(float(L["tolerance"]), 180.0),
                         limit=int(L["max_drags"] if drags is None else drags))
    except RuntimeError as error:
        run.log(f"  {name}: {error}")
        return False


LAYOUT_SLOTS = {"outer_blue": 0, "middle_blue": 1, "middle_pink": 2, "outer_pink": 3}   # the start spots


def run_layout(run, stop_after=None):
    """Plan B for the rules' layout (four cloths side by side across the table at the far tape, nearly touching):
    the steps of layout.sequence in order (worked out by teleop). Each cloth is named by its start spot
    (outer_blue, middle_blue, middle_pink, outer_pink: the colours' order changes from round to round) and followed
    by its colour (colours.known). Steps:
      {pull: <cloth>, out: <m>, in: <m>, press: <corner>, straight: true, drags: <n>}   the arm on its side pulls
                                    it this far away from the middle (and in: towards the arms), pressing near that
                                    corner of it (near_outer, near_inner, far_outer, far_inner, middle) or at
                                    [along, across] (0..1: near->far edge, inner->outer edge); straight: one straight
                                    line, no bow; drags: at most this many; the planner may reach layout.reach
      {pull: <cloth>, to: [x, y]}   ... to there (TABLE m), e.g. sideways along the far tape, out of another's way
      {pull: <cloth>, swing: <deg>, radius: <m>}   pressed on the line base -> its middle (radius from the base,
                                    default 0.38), swept round the base this far outwards: one drag
      {together: [{pull: ...}, {pull: ...}]}   both arms pull at the same time, each its own cloth on its side
      {fold: <cloth>, shift: <m>, near_x: <m>}   into the zone (its y moved by shift, its near edge at near_x, for
                                    the drag and the first fold), fold,
                                    turn back into the middle, fold again
      {park: <cloth>, to: [x, y], via: [x, y]}   its quarter to there by the arm on that side, along park_route
                                    (straight, or first towards the arms then sideways: across no other cloth);
                                    across the middle the other arm first pulls it to via (default (x, 0))
    Then every folded cloth over the tape's near edge is pulled fully inside (tidy_parked). Returns "done" when the
    whole sequence ran, True when it stopped part way (the round then goes on as before), False when the cloths do
    not lie in the layout."""
    from games.cloth_folding.drag import Pose

    s, L = run.s, run.s["layout"]
    res = fresh_look(run, "the start layout")
    if res is None:
        return False
    run.last_result = res
    found = match_layout(s, res)
    if len(found) < 3 or not {1, 2} <= set(found):
        run.log(f"  layout: {len(found)} of the 4 start spots have a cloth on them: not the rules' layout, the "
                f"round as before")
        return False
    cloths = {n: {"colour": found[i].colour, "xy": cloth_xy(found[i])} for n, i in LAYOUT_SLOTS.items() if i in found}
    run.log("  layout: " + ", ".join(f"{n} {c['colour']}" for n, c in cloths.items()))

    def where(name):
        """Where that cloth is now (a fresh look; by its colour when known, else the region nearest where it was)."""
        info = cloths[name]
        r = fresh_look(run, f"where is {name}")
        if r is not None and r.cloths:
            run.last_result = r
            same = [c for c in r.cloths if c.colour == info["colour"]] if info["colour"] in run.known else r.cloths
            if same:
                c = min(same, key=lambda c: float(np.linalg.norm(cloth_xy(c) - info["xy"])))
                info["xy"], info["pose"] = cloth_xy(c), pose_from_corners(c.corners_table)
        return info["xy"]

    def side(name):
        return 1.0 if name.endswith("pink") else -1.0

    def pull(r, k, step, name, overrides=True):
        """One pull step by r (the run, or its copy for one arm of a together step). False: the plan stops."""
        info = cloths[name]
        arm = step.get("arm") or ("follower_pink" if side(name) > 0 else "follower_blue")
        if "swing" in step:                           # as planned from where it was last seen: no look before or after
            return swing(r, k, step, name, arm)
        r.phase(f"plan B {k + 1}: {arm.replace('follower_', '')} pulls {name} ({info['colour']})")
        xy = where(name)
        goal = np.array([float(v) for v in step["to"]]) if "to" in step else \
            xy + np.array([-float(step.get("in", 0.0)), side(name) * float(step.get("out", 0.0))])
        reach, bulges = list(s["drag"]["reach"]), list(s["drag"]["bulges"])
        label = f"plan B {k + 1}: pull {name}"
        try:
            if overrides:
                s["drag"]["reach"] = [reach[0], max(float(reach[1]), float(step.get("reach", L.get("reach", reach[1]))))]
                if step.get("straight"):
                    s["drag"]["bulges"] = [0.0]           # one straight line, no bow
            r.press = step.get("press")               # a corner name or [along, across]: press there
            r.press_inset = step.get("inset")         # how far in from that corner (else layout.press_inset)
            r.min_edge = step.get("min_edge")         # this pull's own minimum distance to the edge
            if r.press is not None:
                r.log(f"  plan B: {name} pressed at {r.press}" + (", straight" if step.get("straight") else ""))
            push_to(r, xy, goal, arm, label, info["colour"], drags=step.get("drags"))
            moved = not any(n == label and ("no reachable drag" in t or "no drag gets it nearer" in t)
                            for n, t in list(r.results))
            if not moved and L.get("stop_on_skip", True):
                r.results.append((f"plan B {k + 1}", f"stopped: {name} could not be pulled"))
                r.log(f"plan B {k + 1}: STOP: {name} could not be pulled (no reachable drag): the steps after "
                      f"it need the room it makes, so the round stops here")
                return False
            return True
        finally:
            if overrides:
                s["drag"]["reach"], s["drag"]["bulges"] = reach, bulges
            r.press, r.press_inset, r.min_edge = None, None, None

    def swing_plan(step, name, arm):
        """(DragPlan, predicted pose, radius) of a swing step, from where the cloth was last seen."""
        from core import arms as arm_config
        from games.cloth_folding.drag import DragPlan

        info = cloths[name]
        xy = np.asarray(info["xy"], float)
        pose = info.get("pose") or Pose(xy.copy(), 0.0, (0.30, 0.30))
        b = arm_config.base(arm)
        base = np.array([float(b["x"]), float(b["y"])])
        v = xy - base
        t = math.radians(float(step["swing"])) * side(name)
        rmax = float(step.get("radius", 0.42))   # further out to the side the arm cannot follow the arc
        if step.get("lead") is not None:
            # pressed on the side it moves towards, step lead [m] in from that edge: the finger pulls the cloth
            # behind it (pressed on the trailing side it pushed it and it crumpled: 2026-11-23)
            u = np.sign(t) * np.array([-v[1], v[0]])
            u /= max(float(np.linalg.norm(u)), 1e-9)
            ca, sa = math.cos(pose.angle), math.sin(pose.angle)
            ext = min((float(pose.size[i]) / 2) / max(abs(float(u @ ax)), 1e-6)
                      for i, ax in enumerate((np.array([ca, sa]), np.array([-sa, ca]))))
            press = xy + u * max(0.0, ext - float(step["lead"]))
        else:
            press = base + v / max(float(np.linalg.norm(v)), 1e-9) * min(float(np.linalg.norm(v)), 0.38)
        pv = press - base
        rad = float(np.linalg.norm(pv))
        if rad > rmax:                           # out of the arc's reach: nearer the base on the same line
            pv, rad = pv * rmax / rad, rmax
        a0 = math.atan2(pv[1], pv[0])
        angles = np.linspace(a0, a0 + t, max(8, int(abs(t) * rad / 0.01)))
        path = np.array([base + rad * np.array([math.cos(a), math.sin(a)]) for a in angles])
        q = xy - base
        centre = base + np.array([math.cos(t) * q[0] - math.sin(t) * q[1], math.sin(t) * q[0] + math.cos(t) * q[1]])
        predicted = Pose(centre, pose.angle + t, pose.size)
        return DragPlan(arm, path[0].copy(), path, pose, predicted, 0.0), predicted, rad

    def swing(r, k, step, name, arm):
        """One aggressive sweep: the finger pressed on the cloth on the line from the arm's base to its middle (at most
        step radius, default 0.38 m from the base: further out to the side the arm cannot follow the arc), then an
        arc round the base by `swing` degrees outwards (left for blue, right for pink), one drag. True when it was
        done (the plan goes on whatever the cloth did: the folds look again)."""
        info = cloths[name]
        plan, predicted, rad = swing_plan(step, name, arm)
        xy = np.asarray(info["xy"], float)
        path = plan.path
        label = f"plan B {k + 1}: swing {name}"
        r.log(f"  {label}: pressed at ({path[0][0]:.2f}, {path[0][1]:.2f}), {rad * 100:.0f} cm from the "
              f"{arm.replace('follower_', '')} base, swept {float(step['swing']):.0f} deg round it; the cloth's middle "
              f"({xy[0]:.2f}, {xy[1]:.2f}) -> about ({predicted.centre[0]:.2f}, {predicted.centre[1]:.2f})")
        r.follow(xy, info["colour"])
        r.drag_speed = float(step.get("speed", s["drag"].get("swing_speed", s["drag"]["speed"])))
        try:
            got = planners.result((k, name)) if planners is not None else None
            if got is not None:
                motion, turn, r.prepared_drag = got
                if not hasattr(r, "finger_turn") or r.finger_turn is getattr(run, "finger_turn", None):
                    r.finger_turn = dict(getattr(run, "finger_turn", {}))
                r.finger_turn[arm] = turn
            else:
                motion = drag_motion(r, plan)
        except RuntimeError as error:
            r.drag_speed = None
            r.log(f"plan B {k + 1}: STOP: the swing of {name} cannot be reached: {error}")
            r.results.append((f"plan B {k + 1}", f"stopped: {name} could not be swung"))
            return False
        try:
            do_drag(r, plan, motion, label)
        finally:
            r.drag_speed = None
            r.prepared_drag = None
        info["xy"], info["pose"] = predicted.centre, predicted      # not looked at again: where the sweep put it
        return True

    def together(k, subs):
        """Both arms pull at the same time (each its own cloth, on its own side): each in a copy of the run (its
        own cloth followed, its own press point), the arms, views and log shared. The drag settings (reach, bow)
        from the first pull."""
        import copy

        first = subs[0]
        reach, bulges = list(s["drag"]["reach"]), list(s["drag"]["bulges"])
        s["drag"]["reach"] = [reach[0], max(float(reach[1]), float(first.get("reach", L.get("reach", reach[1]))))]
        if all(sub.get("straight") for sub in subs):
            s["drag"]["bulges"] = [0.0]
        names = [sub["pull"] for sub in subs if sub.get("pull") in cloths]
        run.phase(f"plan B {k + 1}: together: " + ", ".join(names))
        ok, errors = {}, []

        def one(sub):
            r = copy.copy(run)
            try:
                ok[sub["pull"]] = pull(r, k, sub, sub["pull"], overrides=False)
            except StopRequested:
                ok[sub["pull"]] = False              # q: run.check() below stops the round
            except Exception as error:               # noqa: BLE001 (reported, the plan stops)
                errors.append(error)
                ok[sub["pull"]] = False
            finally:
                run.looks = max(run.looks, r.looks)

        try:
            threads = [threading.Thread(target=one, args=(sub,), daemon=True)
                       for sub in subs if sub.get("pull") in cloths]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        finally:
            s["drag"]["reach"], s["drag"]["bulges"] = reach, bulges
        run.check()
        if errors:
            run.log(f"plan B {k + 1}: STOP: {errors[0]}")
            return False
        return all(ok.values())

    name_of_plan = L.get("plan") or "main"
    steps = L["sequence"] if name_of_plan == "main" else (L.get("plans") or {}).get(name_of_plan)
    if steps is None:
        raise RuntimeError(f"no plan {name_of_plan!r} in config layout.plans ({', '.join(L.get('plans') or {})})")
    run.log(f"  plan B: the {name_of_plan} plan, {len(steps)} steps")
    planners = None
    try:
        planners = Planners(n=int(L.get("planners", 3)))
        import atexit

        atexit.register(planners.close)
        for k, step in enumerate(steps):
            for sub in (step["together"] if "together" in step else [step]):
                nm = sub.get("pull")
                if "swing" in sub and nm in cloths:
                    a = sub.get("arm") or ("follower_pink" if side(nm) > 0 else "follower_blue")
                    planners.submit((k, nm), _sweep_job, a, s, swing_plan(sub, nm, a)[0])
        # the rest worked out ahead too, roughly (the usual spots: the zone never moves): the folds, each cloth's
        # drag into the zone from where it lies (or will lie after its sweep), the parks
        from games.cloth_folding.drag import Pose, target_pose

        side_m = float(s["cloth"]["side"])
        zone = target_pose("zone", (side_m, side_m), s)
        planners.submit(("warm", "fold1"), _warm_job, "fold1", s)
        planners.submit(("warm", "fold2"), _warm_job, "fold2", s)
        moved = {}
        for step in steps:
            for sub in (step["together"] if "together" in step else [step]):
                nm = sub.get("pull")
                if "swing" in sub and nm in cloths:
                    a = sub.get("arm") or ("follower_pink" if side(nm) > 0 else "follower_blue")
                    moved[nm] = swing_plan(sub, nm, a)[1]
        quarter = Pose(np.asarray(zone.centre, float) + np.array([-side_m / 4, 0.0]), 0.0, (side_m / 2, side_m / 2))
        for j, step in enumerate(steps):
            if "fold" in step and step["fold"] in cloths:
                nm = step["fold"]
                start = moved.get(nm) or Pose(np.asarray(cloths[nm]["xy"], float), 0.0, (side_m, side_m))
                planners.submit(("warm", f"zone {j}"), _warm_job, "drag", s, start, zone)
            if "park" in step and "to" in step:
                spot = Pose(np.array([float(v) for v in step["to"]]), 0.0, quarter.size)
                planners.submit(("warm", f"park {j}"), _warm_job, "drag", s, quarter, spot)
        run.log(f"  plan B: the sweeps, the folds, the drags into the zone and the parks worked out in "
                f"{int(L.get('planners', 3))} planning processes meanwhile")
    except Exception as error:                   # noqa: BLE001 (worked out here, as before)
        run.log(f"  (no planning processes: {error}; worked out here)")
        planners = None
    for k, step in enumerate(steps):
        run.check()
        if planners is not None:                      # what the planning processes worked out ahead so far
            for res in planners.ready("warm"):
                for arm, poses in res.items():
                    if arm in run.iks:
                        run.iks[arm].merge(poses)
        if "together" in step:                        # both arms at once, e.g. the two outer cloths pulled back
            run.views.clear_paths()
            if not together(k, step["together"]):
                return "done"
            continue
        kind = next((key for key in ("pull", "fold", "park") if key in step), None)
        name = step.get(kind)
        if kind is None or name not in cloths:
            run.log(f"  plan B step {k + 1}: {step}: skipped (no such cloth on the table)")
            continue
        info = cloths[name]
        run.views.clear_paths()
        if kind == "pull":
            if not pull(run, k, step, name):
                return "done"
        elif kind == "fold":
            xy = where(name)
            blocking = zone_blockers(run, info["colour"], float(step.get("shift", 0.0)),
                                     float(step.get("near_x", s["zone"]["near_x"])))
            if blocking:
                run.results.append((f"plan B {k + 1}", "stopped: the zone is not clear"))
                run.log(f"plan B {k + 1}: STOP: the zone for {name} is not clear: "
                        + ", ".join(f"the {c} cloth lies {mm:.0f} mm into it" for c, mm in blocking)
                        + " (an earlier pull did not make room): nothing is folded onto it")
                return "done"
            run.follow(xy, info["colour"])
            run.cloth_no += 1
            run.phase(f"cloth {LAYOUT_SLOTS[name] + 1} (plan B {k + 1}: {name}, {info['colour']})")
            before = len(run.results)
            shift = float(step.get("shift", 0.0))
            zone_y, near_x = float(s["zone"]["y"]), float(s["zone"]["near_x"])
            tol = (float(s["drag"]["tolerance_m"]), float(s["drag"]["tolerance_deg"]))
            try:
                # square in the zone before folding: a cloth 39 mm / 6 deg off was folded from skewed corners
                ztol = step.get("zone_tolerance", L.get("zone_tolerance"))
                if ztol:
                    s["drag"]["tolerance_m"], s["drag"]["tolerance_deg"] = float(ztol[0]), float(ztol[1])
                s["zone"]["y"] = zone_y + shift
                if "near_x" in step:                     # nearer the arms: the far corners within easy reach
                    s["zone"]["near_x"] = float(step["near_x"])
                if shift or "near_x" in step:
                    run.log(f"  plan B: the zone {shift * 1000:+.0f} mm in y, its near edge at x "
                            f"{float(s['zone']['near_x']):.3f}, for the drag and the first fold")
                run_all(run, stop_after, ("zone", "fold1"), clear=False)
            finally:
                s["zone"]["y"], s["zone"]["near_x"] = zone_y, near_x
                s["drag"]["tolerance_m"], s["drag"]["tolerance_deg"] = tol
            if not any("stopped" in t or "error" in t for _, t in run.results[before:]) and not run.stop.is_set() \
                    and stop_after not in ("zone", "fold1"):
                run_all(run, stop_after, ("turn", "fold2"))
            if any("stopped" in t or "error" in t for _, t in run.results[before:]) or run.stop.is_set():
                run.log(f"  plan B: {name} was not folded: the round goes on as before")
                return True
            if stop_after is not None:
                return True
            where(name)
        else:                                                 # park
            xy = where(name)
            spot = np.array([float(v) for v in step["to"]])
            arm = step.get("arm") or ("follower_pink" if spot[1] >= 0 else "follower_blue")
            run.phase(f"plan B {k + 1}: {name}'s quarter to ({spot[0]:.2f}, {spot[1]:.2f}) ({arm.replace('follower_', '')})")
            pose = info.get("pose") or Pose(np.asarray(xy, float), 0.0, (0.17, 0.17))
            legs = []                                 # (arm, point)
            if xy[1] * spot[1] < 0 and abs(float(xy[1])) > 0.08:
                # across the middle: each arm reaches its own side only. The arm on its side pulls it to the middle
                # (at the spot's x, or the step's via: [x, y], e.g. close to the arms, past a quarter in the zone),
                # then the spot's arm takes it on
                start_arm = "follower_pink" if xy[1] >= 0 else "follower_blue"
                mid = np.array([float(v) for v in step["via"]]) if "via" in step else np.array([float(spot[0]), 0.0])
                run.log(f"  plan B: across the middle: {start_arm.replace('follower_', '')} to "
                        f"({mid[0]:.2f}, {mid[1]:.2f}), then {arm.replace('follower_', '')}")
                legs.append((start_arm, mid))
                pose = Pose(mid, pose.angle, pose.size)
            route = park_route(run, pose, spot, max(float(v) for v in pose.size) / 2) or [spot]
            if len(route) > 1:
                run.log(f"  plan B: first to ({route[0][0]:.2f}, {route[0][1]:.2f}), then into the spot")
            legs += [(arm, point) for point in route]
            here = xy
            for leg_arm, point in legs:
                push_to(run, here, point, leg_arm, f"plan B {k + 1}: park {name}", info["colour"])
                here = where(name)
            run.parked.append(spot.copy())
            run.results.append((f"plan B park {name}", f"at ({here[0]:.2f}, {here[1]:.2f}), planned "
                                                          f"({spot[0]:.2f}, {spot[1]:.2f})"))
    if planners is not None:
        planners.close()
    if not run.stop.is_set() and L.get("tidy", True):
        tidy_parked(run)
    return "done"


def go_home(run):
    """Both arms to the home pose at once (config/arms.yaml home), gripper as it is, before anything is looked at:
    they may start anywhere (limp after the last run), over the cloth."""
    run.phase("0. both arms home")
    errors = []

    def one(arm):
        try:
            run.step(arm, "going home")
            home(run, arm)
            run.step(arm, "home")
        except Exception as error:                   # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=one, args=(arm,), name=f"home-{arm}") for arm in run.robots]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


def stop_home(run):
    """After q: both arms open their grippers where they are (letting go of the cloth), then go home together."""
    from core import arms as arm_config

    run.homing = True
    run.phase("stopped (q): grippers open, both arms home, then limp")

    def one(arm):
        try:
            robot = run.robots[arm]
            q = run.read_q(robot)
            run.step(arm, "q: opening the gripper")
            follow(run, arm, [q], float(arm_config.HOME_GRIPPER), precise=False)
            run.step(arm, "q: going home")
            home(run, arm, float(arm_config.HOME_GRIPPER))
            run.step(arm, "home")
        except Exception as error:                   # noqa: BLE001
            run.log(f"  {arm}: could not go home: {error}")

    threads = [threading.Thread(target=one, args=(arm,), name=f"stop-{arm}") for arm in run.robots]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def execute(robots, camera, s, log=print, stop_after=None, only=None, title="cloth folding", corners=False,
            steps=None, **view_options):
    """Run the round on these arms (real or simulated) and camera, with the views (RunViews: view_options such as
    sim_window, headless, video). steps: instead of the round, steps(run) after both arms are home (e.g. the fast
    fold: games/cloth_folding/fast_fold.py); its results are run.results. Returns [(step, result)]."""
    from games.cloth_folding.run_views import RunViews
    from hardware.arm import read_joints_rad

    from core.paths import OUTPUTS

    out_dir = OUTPUTS / "cloth_folding" / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(out_dir / "run.log", "a", encoding="utf-8")
    plain_log = log
    write_lock = threading.Lock()

    def log(text):                                   # noqa: F811  (the terminal and run.log)
        plain_log(text)
        with write_lock:
            log_file.write(f"{time.strftime('%H:%M:%S')} {text}\n")
            log_file.flush()

    log(f"cloth folding: this run's log, looks and touch.csv in {out_dir}")
    lock = threading.Lock()
    shared = {"joints": {a: (read_joints_rad(r), 40.0) for a, r in robots.items()},
              "step": {a: "waiting" for a in robots}, "targets": {}, "grips": {}, "phase": "starting"}
    views = RunViews(camera, s, {}, shared, lock, None, title=title, log=log, **view_options)
    run = Run(robots, s, views, log, out_dir)
    results = []

    def director():
        try:
            go_home(run)
            if steps is not None:
                steps(run)
                results.extend(run.results)
            elif corners:
                run.phase("corners only: each arm to its corner, then it stops (q: home)")
                corners_step(run, "fold1")
            else:
                done = False
                if not only and run.s["layout"].get("use", True):
                    planned = run_layout(run, stop_after)
                    done = planned == "done" or (bool(planned) and (stop_after is not None or run.stop.is_set()))
                if not done:
                    results.extend(run_cloths(run, stop_after, only))
                else:
                    results.extend(run.results)
                    run.phase("done")
        except StopRequested:
            results.extend(run.results)
            results.append(("stopped", "q pressed: grippers opened, arms home"))
            stop_home(run)
        except Exception as error:                   # noqa: BLE001
            import traceback

            log(traceback.format_exc())
            results.append(("error", f"{type(error).__name__}: {error}"))
            run.phase(f"ERROR: {error}")

    thread = threading.Thread(target=director, name="workflow")
    try:
        thread.start()
        views.loop([thread])
        thread.join()
    finally:
        views.close()
        run.close()
    log("results:")
    for name, text in results:
        log(f"  {name:6s} {text}")
    log(f"the log, looks and touch.csv: {out_dir}")
    log_file.close()
    return results


def main(args, s, log=print):
    """The real arms and the ZED (run_game.py cloth_folding workflow)."""
    from perception.cloth.camera import Zed
    from hardware.arm import connect_robot, park_and_disconnect

    zed = Zed(args)
    robots = {}
    try:
        robots = {arm: connect_robot(arm) for arm in ("follower_pink", "follower_blue")}
        # the tape is found once (the arms home, out of its way) and kept: it does not move, and the arms over it
        # would shift a view found again (every table position with it)
        if getattr(args, "plan", None):
            s["layout"]["plan"] = args.plan             # plan B's step list (--plan NAME)
        return execute(robots, zed, s, log, stop_after=args.stop_after, only=args.only, title="cloth folding",
                       corners=getattr(args, "corners", False), tape_every=1e9)
    finally:
        zed.close()
        for robot in robots.values():                # the run over (done, stopped, Ctrl+C): the arms go limp
            if hasattr(getattr(robot, "config", None), "disable_torque_on_disconnect"):
                robot.config.disable_torque_on_disconnect = True
            park_and_disconnect(robot, park=False, release=True)
