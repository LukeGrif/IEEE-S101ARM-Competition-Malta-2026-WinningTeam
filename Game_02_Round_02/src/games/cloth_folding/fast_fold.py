"""The fast fold: ONE arm folds one cloth in half in a single move that never stops on the way.

    python run_game.py cloth_folding fast-fold                       # REAL ARMS + the ZED (follower_pink): the cloth
                                                                     # folded where it lies
    python run_game.py cloth_folding fast-fold --arm follower_blue   # the other arm: the same fold, mirrored
    python run_game.py cloth_folding fast-fold --arm both           # both arms at once, each the cloths in front of it:
                                                                     # all to a half, then all to a quarter (run_both)
    python run_game.py cloth_folding fast-fold --pull                # drag the cloth into place first, then fold
    python run_game.py cloth_folding fast-fold --duration 2.0        # the move slower (config fast_fold.duration)
    python run_game.py cloth_folding fast-fold --loop                # fold, lay it out again, Enter, fold again ...
    python run_game.py cloth_folding fast-fold --half-only           # the first fold only (no second fold to a quarter)
    python run_game.py cloth_folding fast-fold --quarter-only        # a cloth already folded in half: the second fold only
    python run_game.py cloth_folding fast-fold --plan-only           # the plan's numbers for a cloth in place: no arm
    python run_game.py cloth_folding sim --fast-fold [--arm A]       # the same code on the simulated arm and cloth

The steps (config/games/cloth_folding.yaml fast_fold; q in the camera window stops the arm, opens it and sends it home):

  1. look   the one cloth and its four corners. The whole fold is planned from them, where the cloth lies (at the
            far edge of the taped square too, turned or not), before the arm moves: this is the LAST look. A cloth
            lying far from the arm is folded there all the same (fast_fold.fit_to_reach): the wrist tips out as
            early as the reach asks, and the mid point is pulled in towards the grabbed corner so the held corner
            stays within fast_fold.swing_reach of the arm's base.
  2. pull   NOT by default. Only with --pull / fast_fold.pull_first (always, before the first plan), or with
            fast_fold.pull_if_unreachable when the arm cannot fold the cloth where it lies: the arm presses a
            fingertip on the cloth and drags it towards itself (the round's drag planner, one arm) until its near
            edge is fast_fold.near_edge inside the black tape and its edges run along the tape, in front of the
            arm; close enough is enough (fast_fold.tolerance). The drag's last look, the arm home again, is then
            the last look and the fold is planned from it.
  3. grab   the near corner on the arm's side ("bottom left" seen from the arm: S). The gripper comes straight down,
            turned 45 deg: the jaws close along the cloth's diagonal, the fixed finger on the cloth
            (fast_fold.inset inside the corner), the moving jaw past the corner's tip. Down until the current feels
            the table, pressed, closed on the cloth (as the round's folds grip).
  4. swing  one timed joint trajectory, streamed fast_fold.rate times a second, no pause, no look and no current
            check on the way: the held corner goes in a straight line from S up to the mid point M (fast_fold.mid:
            9 cm in from the far corner on the other side along both edges, 9 cm over the table), round a bend
            (fast_fold.blend: it never slows to a stop there) on to the point fast_fold.end_drop straight over E,
            round a small bend (fast_fold.end_blend) and straight down onto E as it was seen in the last look.
            Numbering the corners 1-4 anticlockwise seen from above with the arms at the bottom, 1 the grabbed one:
            the held corner goes 1 -> (near 3) -> E, E = 2 (fast_fold.end_corner near: the near corner on the other
            side) or 4 (far: the far corner on the arm's side) (end_drop null: M -> E in one slanted line). The fingertips follow that path; the wrist tips over smoothly on the way
            (straight down at S, fast_fold.tilt_end from down at E: the arm reaches E only tipped out) and turns to
            keep the jaws along the diagonal.
  5. open   the arm stops at E, opens gently, lifts and goes home. A last look says whether the cloth is now a half.

  6. second fold (fast_fold.quarter; fold_quarter; not with --half-only): the half to a quarter with the same arm, the
            way the round's two arms do it (fold2). After the 1 -> 3 -> 2 fold the half's short edge lies along the
            tape, facing the arm: its MIDDLE is gripped (the jaws along the long side, the fixed finger on the
            cloth), lifted straight up (fold2.lift_height, or as high as the arm reaches), the camera looks again at
            the top (the far edge's corners as they lie then), a straight line down onto the far edge's middle,
            touch, open, lift, home; a look says whether it is a quarter. A half the arm cannot fold where it lies
            (folded far out, its far edge is out of reach) is dragged closer once first (its short edge along the
            tape, fast_fold.quarter.offset beside the arm's base line: quarter.pull_if_unreachable).

The other arm stays at home (both are connected: the camera leaves both out of the picture by their joint angles).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

ARMS = ("follower_pink", "follower_blue")
LEVER = 0.05                     # [m per rad] how an angle error weighs against a position error in the IK


def settings(s):
    """The fold's grip settings (fold_half, then fold) with fast_fold's own over them."""
    return {**s["fold_half"], **s["fold"], **s["fast_fold"]}


def unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


# ---------------------------------------------------------------------------------------------- where the cloth goes
def base_xy(arm):
    from core import arms as arm_config

    b = arm_config.base(arm)
    return np.array([float(b["x"]), float(b["y"])])


def target_pose(s, arm, size=None):
    """Where the pull leaves the cloth (drag.Pose, TABLE): its near edge fast_fold.near_edge inside the tape's inner
    near edge, its edges along the tape, its centre at fast_fold.y (null: in front of the arm's base), kept
    fast_fold.side_edge inside the side tape. size: (long, short) [m] as seen (default: the cloth's side)."""
    from games.cloth_folding.drag import Pose
    from games.cloth_folding.workflow import target_rectangle

    f = s["fast_fold"]
    side = float(s["cloth"]["side"])
    long, short = (side, side) if size is None else (float(size[0]), float(size[1]))
    x0, _, y0, y1 = target_rectangle(s)
    y = f.get("y")
    y = float(base_xy(arm)[1]) if y is None else float(y)
    room = float(f["side_edge"]) + short / 2
    near = float(f["near_edge"])
    by = float(base_xy(arm)[1])
    if grab_side(arm, f.get("corner", "outer")) * (by if by else 1.0) < 0:
        # the corner it grabs is the one towards the table's middle (blue folding left, pink folding right): pulled
        # right in, that corner and the put-down point come too close beside the arm's own base: less far in, and
        # towards the table's middle
        near = float(f.get("near_edge_inner", near))
        if f.get("y") is None:
            y -= math.copysign(float(f.get("y_inner", 0.0)), by if by else 1.0)
    y = float(np.clip(y, y0 + room, y1 - room))
    return Pose(np.array([x0 + near + long / 2, y]), 0.0, (long, short))


# ---------------------------------------------------------------------------------------------- the fold's points
@dataclass
class Corners:
    """The cloth's four corners by their part in the fold (TABLE xy [m]). Numbered 1-4 anticlockwise seen from above
    with the arms at the bottom, from the grabbed one: 1 grab, 2 near_other, 3 across, 4 far_own."""
    grab: np.ndarray             # 1, S: the near corner on the arm's side ("bottom left" seen from the arm)
    end: np.ndarray              # E: the corner the held corner is put on: 4 (far_own) or 2 (near_other), by
                                 # fast_fold.end_corner
    across: np.ndarray           # 3: the far corner on the other side ("top right"): the mid point is measured from it
    near_other: np.ndarray       # 2: the near corner on the other side ("bottom right")
    far_own: np.ndarray          # 4: the far corner on the arm's side ("top left")


def grab_side(arm, which="outer"):
    """+1: the near corner at the larger TABLE y is grabbed (the left one, seen from the arms looking out over the
    table), -1: the right one. which: left, right, or outer: the arm's own side of the table (pink left, blue right:
    blue's fold is pink's mirrored)."""
    if which == "left":
        return 1.0
    if which == "right":
        return -1.0
    if which != "outer":
        raise ValueError(f"fast_fold.corner: {which!r} (outer, left or right)")
    return 1.0 if base_xy(arm)[1] >= 0.0 else -1.0


def fold_corners(corners_table, arm, which="outer", end="far"):
    """The Corners of a cloth from its four corners in order round it (4 x 2, TABLE): the near edge is the side whose
    middle is nearest the arms (smallest x). end: "far" (E is corner 4, the far corner on the arm's side: 1 -> 3 -> 4)
    or "near" (E is corner 2, the near corner on the other side: 1 -> 3 -> 2)."""
    c = np.asarray(corners_table, float)[:, :2]
    if c.shape != (4, 2):
        raise ValueError("four corners (x, y) are needed")
    k = min(range(4), key=lambda i: (c[i][0] + c[(i + 1) % 4][0]) / 2)
    a, b = k, (k + 1) % 4                                # the near edge's two corners (neighbours)
    side = grab_side(arm, which)
    grab, other = (a, b) if side * c[a][1] >= side * c[b][1] else (b, a)
    step = (grab - other) % 4                            # 1 or 3: the way round the cloth from other to grab
    across = (other - step) % 4
    if end not in ("far", "near"):
        raise ValueError(f"fast_fold.end_corner: {end!r} (far: 1 -> 3 -> 4, near: 1 -> 3 -> 2)")
    far = (grab + step) % 4                              # the far corner on the arm's side (4)
    e = far if end == "far" else other                   # E: 4, or 2 (the near corner on the other side)
    return Corners(c[grab].copy(), c[e].copy(), c[across].copy(), c[other].copy(), c[far].copy())


def fold_points(k: Corners, f):
    """(S, M, E, diagonal): the held point's start, mid and end (TABLE xyz, z over the table top) and the unit
    direction (xy) from the grabbed corner into the cloth along its diagonal. The held point is the fixed finger's
    middle: fast_fold.inset inside the corner along the diagonal at S, as far inside the far corner at E."""
    thick = float(f["cloth_thickness"])
    inset = float(f["inset"])
    mid = f["mid"]
    diag = unit(k.across - k.grab)
    S = np.array([*(k.grab + diag * inset), thick - float(f["press_depth"])])
    down, along = unit(k.near_other - k.across), unit(k.far_own - k.across)   # from 3: towards 2, towards 4
    M = np.array([*(k.across + down * float(mid["down"]) + along * float(mid["across"])), float(mid["up"])])
    into = (unit(k.across - k.end) + unit(k.grab - k.end)) * inset / math.sqrt(2.0)   # E's neighbours are 1 and 3
    past = float(f.get("end_past") or 0.0)              # the held corner put this much further out (it landed short)
    E = np.array([*(k.end + into + unit(k.end - k.grab) * past), 2.0 * thick + float(f["end_above"])])
    return S, M, E, diag


def swing_path(S, M, E, blend, step, over_end=None, end_blend=None):
    """The held point's path: S -> M in a straight line, a rounded bend at M (a quadratic curve between the points
    `blend` before and after M on the two lines, M its control point), then straight on to E. With over_end (a point
    straight over E): S -> M -> over_end -> E, the last leg straight down onto E (its bend rounded by end_blend,
    default `blend`). Returns (points n x 3, the length along the path up to each point [m]); the points about `step`
    apart, half that in the bends."""
    way = [S, M] + ([over_end] if over_end is not None else []) + [E]
    blends = [blend] + ([blend if end_blend is None else end_blend] if over_end is not None else [])
    return polyline_path(way, blends, step)


def polyline_path(way, blends, step):
    """Straight lines through the points `way`, each inner corner rounded by its `blends` entry [m] (a quadratic curve
    between the points that far before and after it, the corner its control point; at most 0.4 x the shorter leg)."""
    way = [np.asarray(p, float) for p in way]
    legs = [float(np.linalg.norm(b - a)) for a, b in zip(way[:-1], way[1:])]
    if min(legs) < 1e-6:
        raise ValueError("the fold's path points must differ")

    def line(p, q):
        n = max(1, int(math.ceil(np.linalg.norm(q - p) / step)))
        return p[None, :] + (q - p)[None, :] * np.linspace(0.0, 1.0, n + 1)[:, None]

    parts, start = [], way[0]
    for i, C in enumerate(way[1:-1], start=1):
        prev, nxt = way[i - 1], way[i + 1]
        b = float(np.clip(blends[i - 1], 0.0, 0.4 * min(legs[i - 1], legs[i])))
        A, B = C + (prev - C) * (b / legs[i - 1]), C + (nxt - C) * (b / legs[i])
        parts.append(line(start, A)[1 if parts else 0:])
        if b > 1e-9:
            chord = float(np.linalg.norm(A - C) + np.linalg.norm(B - C))
            t = np.linspace(0.0, 1.0, max(4, int(math.ceil(chord / (step / 2.0)))) + 1)[:, None]
            parts.append(((1 - t) ** 2 * A + 2 * (1 - t) * t * C + t ** 2 * B)[1:])
        start = B
    parts.append(line(start, way[-1])[1 if parts else 0:])
    pts = np.vstack(parts)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-12])
    pts = pts[keep]
    return pts, np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def over_end_point(M, E, f):
    """The point straight over E the held corner comes down from (fast_fold.end_drop [m] over the table, at most M's
    height); None when end_drop is null or 0 (then M -> E is one slanted line)."""
    drop = f.get("end_drop")
    if not drop:
        return None
    z = min(float(drop), float(M[2]))
    return np.array([E[0], E[1], z]) if z > E[2] + 0.005 else None


def smoothstep(u):
    u = np.clip(np.asarray(u, float), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


# ---------------------------------------------------------------------------------------------- the IK of the swing
class SwingIK:
    """Poses for the swing, solved to convergence (ArmIK.solve is for near top-down poses and stops within a tolerance:
    its poses in a row make uneven joint steps). Five joints, five wishes: the HELD POINT (the fixed finger's middle
    at the fingertips: where the cloth's corner is pinched) at a TABLE point, the gripper tipped a given angle from
    straight down in the arm's own vertical plane (away from the base: the only way this arm can tip), and the fixed
    finger pointing a given way over the table."""

    def __init__(self, ik, s):
        from hardware.gripper import FINGER_THICK, FIXED_FACE, tip_below_grasp

        self.ik, self.arm = ik, ik.arm
        self.base = base_xy(ik.arm)
        self.tip = float(tip_below_grasp())
        self.off = FIXED_FACE + FINGER_THICK / 2
        # the real fixed finger's side of the grasp frame's x axis (as sim/twin.py gripper_points has it): the
        # URDF's, flipped by fold_half.flip_jaws, and by fold.roll_180 (workflow.fixed_direction turns the IK's wish)
        self.sign = float(ik.side) * (-1.0 if s.get("fold", {}).get("roll_180", False) else 1.0)
        w = ik.world
        low, high = np.asarray(w._base_lower, float).copy(), np.asarray(w._base_upper, float).copy()
        roll = math.radians(float(s["fold_half"].get("roll_limit_deg", 0.0)))    # as ArmIK._newton: the wrist turns on
        low[4], high[4] = min(low[4], -roll), max(high[4], roll)
        self.low, self.high = low, high

    def held(self, q):
        """(the held point TABLE xyz, the tilt from straight down in the arm's plane [rad], the fixed finger's
        direction over the table: unit xy) of the joint pose q."""

        with self.ik.lock:
            p, R = self.ik._frame(q)
        return self._held(p, R)

    def _held(self, p, R):
        fixed = self.sign * R[:, 0]
        h = p + R[:, 2] * self.tip + fixed * self.off
        rad = unit(h[:2] - self.base)
        return h, math.atan2(float(R[:2, 2] @ rad), -float(R[2, 2])), unit(fixed[:2])

    def _residual(self, q, point, tilt, direction):
        p, R = self.ik._frame(q)
        h, t, fixed = self._held(p, R)
        turn = math.atan2(fixed[0] * direction[1] - fixed[1] * direction[0], float(fixed @ direction))
        return np.array([*(h - point), LEVER * (t - tilt), LEVER * turn])

    def solve(self, point, tilt_deg, direction, seed, iterations=80):
        """The joint pose (rad) with the held point at `point`, tipped tilt_deg, the fixed finger along `direction`
        (unit xy), nearest `seed`; None when there is none within the joint limits (0.2 mm, 0.2 deg)."""

        point, direction = np.asarray(point, float), unit(direction)
        tilt = math.radians(float(tilt_deg))
        q = np.clip(np.asarray(seed, float)[:5], self.low, self.high)
        with self.ik.lock:
            r = self._residual(q, point, tilt, direction)
            damping = 1e-4
            for _ in range(iterations):
                if np.linalg.norm(r[:3]) < 2e-4 and np.max(np.abs(r[3:])) < LEVER * math.radians(0.2):
                    return q
                J = np.empty((5, 5))
                for j in range(5):
                    dq = np.zeros(5)
                    dq[j] = 1e-4 if q[j] + 1e-4 <= self.high[j] else -1e-4
                    J[:, j] = (self._residual(q + dq, point, tilt, direction) - r) / dq[j]
                step = np.linalg.solve(J.T @ J + damping * np.eye(5), -J.T @ r)
                step *= min(1.0, 0.3 / max(float(np.max(np.abs(step))), 1e-12))      # at most 0.3 rad a step
                q_new = np.clip(q + step, self.low, self.high)
                r_new = self._residual(q_new, point, tilt, direction)
                if r_new @ r_new < r @ r:
                    q, r, damping = q_new, r_new, max(damping / 3.0, 1e-7)
                else:
                    damping *= 5.0
                    if damping > 1e4:
                        break
            if np.linalg.norm(r[:3]) < 2e-4 and np.max(np.abs(r[3:])) < LEVER * math.radians(0.2):
                return q
        return None

    def lowest(self, poses):
        """How far the lowest point of the forearm, wrist and gripper is over the table top [m] at each of these poses
        (negative: under it), the jaws closed as they are on the cloth: their collision shapes against a plane at
        the table's height."""
        import pybullet as pb

        from planning.ik import find_link_index

        w = self.ik.world
        out = []
        with self.ik.lock:
            first = find_link_index(w.robot, "lower_arm_link", w.client)     # this link and all after it
            shape = pb.createCollisionShape(pb.GEOM_PLANE, physicsClientId=w.client)
            plane = pb.createMultiBody(0, shape, basePosition=[0.0, 0.0, -float(self.ik.to_table[2, 3])],
                                       physicsClientId=w.client)
            try:
                w.set_gripper(0.0)
                for q in poses:
                    w.checker._set_joint_state(q)
                    near = pb.getClosestPoints(w.robot, plane, 1.0, physicsClientId=w.client)
                    out.append(min((float(c[8]) for c in near if c[3] >= first), default=1.0))
            finally:
                w.set_gripper(None)
                pb.removeBody(plane, physicsClientId=w.client)
        return np.array(out)


    def self_gap(self, poses, gripper):
        """The smallest gap [m] at each of these poses between the arm's own base and shoulder (and its upper arm) and
        its wrist, gripper and moving jaw (negative: they overlap), the jaws `gripper` open (0..1): beside its own
        base the gripper comes down into the shoulder, which reach alone does not see."""
        import pybullet as pb

        from planning.ik import find_link_index

        w = self.ik.world
        link = {name: find_link_index(w.robot, name, w.client) for name in
                ("base_link", "shoulder_link", "upper_arm_link", "wrist_link", "gripper_link",
                 "moving_jaw_so101_v1_link")}
        near = (-1, link["base_link"], link["shoulder_link"])
        far = (link["wrist_link"], link["gripper_link"], link["moving_jaw_so101_v1_link"])
        pairs = [(a, b) for a in near for b in far] + [(link["upper_arm_link"], b) for b in far[1:]]
        out = []
        with self.ik.lock:
            try:
                w.set_gripper(float(gripper))
                for q in poses:
                    w.checker._set_joint_state(q)
                    gaps = [float(c[8]) for a, b in pairs for c in
                            pb.getClosestPoints(w.robot, w.robot, 0.2, linkIndexA=a, linkIndexB=b, physicsClientId=w.client)]
                    out.append(min(gaps, default=0.2))
            finally:
                w.set_gripper(None)
        return np.array(out)


# ---------------------------------------------------------------------------------------------- when: the time law
def time_law(length, q, duration, joint_speed, joint_accel, path_accel):
    """When each pose of the path is passed: the times [s] (n,), 0 at the first. length: the way along the path up to
    each pose [m]; q: the poses (n x 5 rad). The speed along the path starts and ends at zero and is never zero in
    between; it speeds up and slows down by at most path_accel [m/s^2], no joint turns faster than joint_speed
    [rad/s], and where the joints' path bends (the corner at the mid point) it slows so that no joint needs more
    than joint_accel [rad/s^2] for the bend. The cruising speed is the one that makes the whole move take
    `duration` [s]; when the limits do not allow that, the fastest they allow. Returns (times, the cruising speed
    [m/s], whether `duration` was met)."""
    length, q = np.asarray(length, float), np.asarray(q, float)
    ds = np.diff(length)
    if len(length) < 3 or np.any(ds <= 0):
        raise ValueError("the path needs at least 3 poses, each further along than the one before")
    slope = np.diff(q, axis=0) / ds[:, None]                              # each joint's turn per metre [rad/m]
    cap = np.full(len(length), np.inf)
    seg = joint_speed / np.maximum(np.max(np.abs(slope), axis=1), 1e-9)    # per stretch between two poses
    cap[:-1] = np.minimum(cap[:-1], seg)
    cap[1:] = np.minimum(cap[1:], seg)
    bend = np.max(np.abs(np.diff(slope, axis=0)), axis=1) / ((ds[:-1] + ds[1:]) / 2.0)   # [rad/m^2] at inner poses
    cap[1:-1] = np.minimum(cap[1:-1], np.sqrt(joint_accel / np.maximum(bend, 1e-9)))

    def speeds(cruise):
        v = np.minimum(cap, cruise)
        v[0] = v[-1] = 0.0
        for i in range(len(ds)):                                           # speeding up from the start
            v[i + 1] = min(v[i + 1], math.sqrt(v[i] ** 2 + 2.0 * path_accel * ds[i]))
        for i in range(len(ds) - 1, -1, -1):                               # slowing down to the end
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * path_accel * ds[i]))
        return v

    def total(cruise):
        v = speeds(cruise)
        return float(np.sum(2.0 * ds / (v[:-1] + v[1:])))

    low, high = 0.01, 5.0
    met = total(high) <= duration
    if met:
        for _ in range(60):
            mid = 0.5 * (low + high)
            low, high = (low, mid) if total(mid) <= duration else (mid, high)
    cruise = high
    v = speeds(cruise)
    times = np.concatenate([[0.0], np.cumsum(2.0 * ds / (v[:-1] + v[1:]))])
    return times, float(min(cruise, float(np.max(v)))), bool(met)


# ---------------------------------------------------------------------------------------------- the plan
@dataclass
class FoldPlan:
    arm: str
    corners: Corners
    S: np.ndarray                # the held point's start, mid and end (TABLE xyz)
    M: np.ndarray
    E: np.ndarray
    direction: np.ndarray        # the fixed finger's direction over the table at the grab (unit xy: the diagonal)
    above: list                  # the pose over the corner (one), the gripper straight down (or tipped out: grip_tilt)
    line: list                   # down onto the corner, 2 mm apart (the touch stops on the table)
    expected: int                # the line's index where the model has the table
    points: np.ndarray           # the held point's path (n x 3)
    length: np.ndarray           # the way along it up to each point [m]
    tilt: np.ndarray             # the gripper's tilt from straight down at each point [deg]
    q: np.ndarray                # the joint pose at each point (n x 5 rad)
    times: np.ndarray            # when each is passed [s]
    lift: list                   # after the release: up
    notes: list = field(default_factory=list)

    @property
    def duration(self):
        return float(self.times[-1])

    def q_at(self, t):
        """The joint pose [rad] at time t [s] of the swing (the first before it starts, the last after its end)."""
        return np.array([np.interp(t, self.times, self.q[:, j]) for j in range(5)])

    def joint_speeds(self):
        """Each joint's top speed over the swing [deg/s]."""
        dt = np.maximum(np.diff(self.times), 1e-9)
        return np.degrees(np.max(np.abs(np.diff(self.q, axis=0)) / dt[:, None], axis=0))

    def summary(self):
        from hardware.arm import ARM_JOINTS

        sp, deg = self.joint_speeds(), np.degrees(self.q)
        travel = np.sum(np.abs(np.diff(deg, axis=0)), axis=0)
        slowest = float(np.min(np.diff(self.length)[1:-1] / np.maximum(np.diff(self.times)[1:-1], 1e-9)))
        return [f"{self.arm}: corner S ({self.corners.grab[0]:.3f}, {self.corners.grab[1]:.3f}) -> mid M "
                f"({self.M[0]:.3f}, {self.M[1]:.3f}, {self.M[2]:.3f}) -> corner E ({self.corners.end[0]:.3f}, "
                f"{self.corners.end[1]:.3f})",
                f"the swing: {self.length[-1] * 100:.0f} cm in {self.duration:.2f} s ({len(self.q)} poses), never "
                f"slower than {slowest * 100:.0f} cm/s on the way; tilt {self.tilt[0]:.0f} deg at S, "
                f"{np.interp(self._mid_length(), self.length, self.tilt):.0f} at M, {self.tilt[-1]:.0f} at E",
                "joints (travel, top speed): " + ", ".join(f"{n} {tr:.0f} deg {v:.0f} deg/s"
                                                           for n, tr, v in zip(ARM_JOINTS, travel, sp)),
                *self.notes]

    def _mid_length(self):
        return float(self.length[int(np.argmin(np.linalg.norm(self.points - self.M, axis=1)))])


def _directions(points, base, direction, mode):
    """The fixed finger's direction over the table at each path point: "table": the same all the way (the jaws stay
    along the diagonal: the wrist turns as the arm swings); "arm": turning with the arm (the wrist's roll hardly
    moves)."""
    if mode == "table":
        return [np.asarray(direction, float)] * len(points)
    if mode != "arm":
        raise ValueError(f"fast_fold.jaws: {mode!r} (table or arm)")
    r0 = points[0][:2] - base
    out = []
    for p in points:
        r = p[:2] - base
        a = math.atan2(r[1], r[0]) - math.atan2(r0[1], r0[0])
        c, sn = math.cos(a), math.sin(a)
        out.append(np.array([c * direction[0] - sn * direction[1], sn * direction[0] + c * direction[1]]))
    return out


def _solve_path(swing, points, tilts, directions, seed):
    """(the poses n x 5, None) or (None, the index where no pose was found)."""
    q, out = np.asarray(seed, float), []
    for i, (p, tilt, d) in enumerate(zip(points, tilts, directions)):
        q = swing.solve(p, tilt, d, q)
        if q is None:
            return None, i
        out.append(q)
    return np.array(out), None


def _reach_tilts(swing, points, length, directions, seed, limit, start=0.0):
    """The gripper's tilt along a path that the smooth rise from straight down does not reach (the cloth lies far
    from the arm: straight down the arm ends ~31 cm out): every 1.5 cm of the path the smallest tilt (5 deg steps,
    at most `limit`) with a pose there, found walking along it, 10 deg added (not at the start), then smoothed over
    ~10 cm. Returns ([the tilt at each point [deg]: smoothed; the same never under the 10 deg more (tried when the
    smoothed one cuts a corner the arm cannot)], None), or (None, the index of the first point no tilt reaches)."""
    n = len(points)
    spacing = float(length[-1]) / max(n - 1, 1)
    stride = max(1, int(round(0.015 / max(spacing, 1e-9))))
    index = sorted(set(list(range(0, n, stride)) + [n - 1]))
    need, q, last = [], np.asarray(seed, float), float(start)
    for i in index:
        hit = None
        lowest = float(start) if i == 0 else max(0.0, last - 10.0)   # at S: the grip's own tilt (start), not less
        for tilt in np.arange(lowest, limit + 1e-9, 5.0):
            q1 = swing.solve(points[i], float(tilt), directions[i], q)
            if q1 is not None:
                hit = (float(tilt), q1)
                break
        if hit is None:
            return None, i
        need.append(hit[0])
        last, q = hit
    least = np.interp(length, length[index], need)
    # a little more than the least that reaches (there the arm is stretched right out and creeps), none at the start
    raw = np.minimum(least + 10.0 * smoothstep(length / 0.05), np.maximum(limit, least))
    window = max(3, int(round(0.10 / max(spacing, 1e-9))) | 1)
    kernel = np.ones(window) / window

    def averaged(values):
        padded = np.concatenate([np.full(window // 2, values[0]), values, np.full(window // 2, values[-1])])
        return np.convolve(padded, kernel, mode="valid")

    smooth = averaged(averaged(raw))                     # no steps left in it
    smooth = smooth - (smooth[0] - least[0]) * (1.0 - smoothstep(length / 0.04))     # the start's own tilt at the start
    smooth = np.clip(smooth, 0.0, limit)
    kept = raw.copy()                                    # the same, never under `raw` (when `smooth` cuts a corner)
    for _ in range(4):
        kept = np.maximum(averaged(kept), raw)
    kept = np.minimum(np.maximum(np.minimum(kept, raw[0] + 600.0 * length), raw), limit)
    return [smooth, kept], None


def _plan_swing(swing, arm, S, M, E, diag, pressed, f, rise=True, start_tilt=0.0):
    """The swing through S, M, E from the pressed pose: (the held point's path n x 3, the length along it, the tilt
    at each point [deg], the poses n x 5, notes, whether the tilt is the slow rise). The tilt rises smoothly from
    start_tilt (the grip's: 0, straight down, unless the corner is out of reach so) at S to its value at E (the point over E), fast_fold.tilt_end or the middle of those that reach; where no such
    rise reaches (the cloth far from the arm), or with rise false, and fast_fold.fit_to_reach is on, the tilt rises
    as early as the reach asks (_reach_tilts). RuntimeError: out of reach."""
    notes = []
    over = over_end_point(M, E, f)
    points, length = swing_path(S, M, E, float(f["blend"]), float(f["path_step"]), over, f.get("end_blend"))
    if over is not None:                                 # tipped fully by the point over E: the drop is straight down
        top = float(length[int(np.argmin(np.linalg.norm(points - over, axis=1)))])
        u = np.minimum(length / max(top, 1e-9), 1.0)
    else:
        u = length / length[-1]
    limit = float(f["max_tilt_deg"])
    wanted = f.get("tilt_end")
    t0 = float(start_tilt)
    ends = [max(float(wanted), t0)] if wanted is not None else \
        [float(v) for v in np.arange(max(30.0, t0), limit + 1e-9, 5.0)]
    modes = [f.get("jaws", "table")] + [m for m in ("table", "arm") if m != f.get("jaws", "table")]
    found, failed = [], 0
    for mode in modes if rise else []:
        directions = _directions(points, swing.base, diag, mode)
        for end in ends:
            tilts = t0 + (end - t0) * smoothstep(u)
            qs, bad = _solve_path(swing, points, tilts, directions, pressed)
            if qs is None:
                failed = failed or bad
                continue
            found.append((end, tilts, qs))
        if found:
            if mode != modes[0]:
                notes.append(f"NOTE jaws \"{modes[0]}\" has no reachable swing: planned with jaws \"{mode}\"")
            break
    if found:
        end, tilts, qs = found[len(found) // 2] if wanted is None else found[0]   # the middle one: room both ways
        if wanted is None and len(found) > 1:
            notes.append(f"tilt at E: {found[0][0]:.0f}..{found[-1][0]:.0f} deg reach it, {end:.0f} taken")
        return points, length, tilts, qs, notes, True
    if f.get("fit_to_reach", True):
        for mode in modes:
            directions = _directions(points, swing.base, diag, mode)
            profiles, bad = _reach_tilts(swing, points, length, directions, pressed, limit, start=t0)
            if profiles is None:
                failed = bad                             # no tilt at all reaches this point: the one to report
                continue
            for eased in profiles:
                qs, bad = _solve_path(swing, points, eased, directions, pressed)
                if qs is not None:
                    notes.append(f"NOTE the cloth lies far from the arm: the wrist tips out as early as the reach "
                                 f"asks (up to {float(eased.max()):.0f} deg on the way, {float(eased[-1]):.0f} at E)"
                                 + ("" if mode == modes[0] else f", jaws \"{mode}\""))
                    return points, length, eased, qs, notes, False
    p = points[failed]
    raise RuntimeError(f"{arm}: the swing is out of reach {length[failed] * 100:.0f} cm along it, at "
                       f"({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}), {np.linalg.norm(p[:2] - swing.base):.2f} m from "
                       f"the base (tilts up to {limit:.0f} deg tried): the cloth must lie nearer the arm")


def plan_fold(ik, corners_table, arm, s, log=print):
    """The whole fold for the cloth with these corners (4 x 2 TABLE, in order round it), planned before anything
    moves: over the corner, down onto it, the swing S -> M -> E with its times, the lift after. A cloth lying far from
    the arm is folded where it lies when the arm can (fast_fold.fit_to_reach): the wrist tips out earlier, and a mid
    point out of reach is pulled in towards the grabbed corner. RuntimeError when the arm cannot do it at all."""
    from games.cloth_folding.workflow import fixed_direction, grip_tcp
    from hardware.arm import HOME_Q

    own = (s["fast_fold"].get("duration_by_arm") or {}).get(arm)      # this arm's own swing time, if set
    if own:
        s = {**s, "fast_fold": {**s["fast_fold"], "duration": float(own)}}
    f = settings(s)
    k = fold_corners(corners_table, arm, f.get("corner", "outer"), f.get("end_corner", "far"))
    S, M, E, diag = fold_points(k, f)
    swing = SwingIK(ik, s)
    thick, notes = float(f["cloth_thickness"]), []

    # over the corner and down onto it: the gripper straight down, the jaws along the diagonal. The first pose from
    # the round's own IK (it searches the arm's postures), then solved exactly
    z_top = thick + float(f["approach_height"])
    tcp = grip_tcp(k.grab, diag, f)
    rough = ik.solve(np.array([tcp[0], tcp[1], swing.tip + z_top]), fixed_direction(diag, f), HOME_Q)
    def grip_line(tilt, seed):
        """(the pose over the corner, the line down onto it) with the gripper tipped `tilt` deg, or None."""
        top = q = swing.solve(np.array([S[0], S[1], z_top]), tilt, diag, seed)
        if q is None:
            return None
        down = []
        for z in np.arange(z_top, thick - float(f["press_max"]) - 1e-9, -0.002):
            q1 = swing.solve(np.array([S[0], S[1], z]), tilt, diag, q)
            if q1 is None:
                if z <= S[2] + 1e-9:                     # under the pressed height: the line may end here
                    break
                return None
            down.append(q1)
            q = q1
        if tilt > 0.0 and float(np.min(swing.lowest(down))) < -(float(f["press_max"]) + 0.003):
            return None                                  # tipped, another part of the gripper goes into the table
        return top, down

    # straight down when the arm reaches the corner so; a corner farther out (straight down the arm ends ~31 cm from
    # its base) gripped tipped out, as little as reaches (fast_fold.grip_max_tilt); the swing starts at that tilt
    grip_tilt, got = 0.0, None
    seeds = [rough] if rough is not None else []
    seeds.append(np.asarray(HOME_Q, float))
    for tilt in np.arange(0.0, float(f.get("grip_max_tilt", 45.0)) + 1e-9, 5.0):
        for seed in seeds:
            got = grip_line(float(tilt), seed)
            if got is not None:
                break
        if got is not None:
            grip_tilt = float(tilt)
            break
    if got is None:
        raise RuntimeError(f"{arm}: the corner ({k.grab[0]:.3f}, {k.grab[1]:.3f}) is out of reach, straight down or "
                           f"tipped out up to fast_fold.grip_max_tilt {float(f.get('grip_max_tilt', 45.0)):.0f} deg "
                           f"({np.linalg.norm(k.grab - swing.base) * 100:.0f} cm from the base)")
    top, line = got
    above = [top]
    if grip_tilt > 0.0:
        notes.append(f"NOTE the corner ({k.grab[0]:.3f}, {k.grab[1]:.3f}) is {np.linalg.norm(k.grab - swing.base) * 100:.0f} "
                     f"cm from the base, out of reach straight down: gripped tipped out {grip_tilt:.0f} deg")
    expected = int(round(float(f["approach_height"]) / 0.002))
    pressed = line[min(len(line) - 1, expected + int(round(float(f["press_depth"]) / 0.002)))]

    # the swing: as fast_fold.mid puts it when the arm reaches that; a cloth lying further out is folded where it
    # lies all the same: the mid point pulled in towards the grabbed corner, only as far as the reach asks
    M_asked = M

    def mid_at(fit):
        m = M_asked.copy()
        m[:2] = S[:2] + fit * (M_asked[:2] - S[:2])
        return m

    def farthest(fit):                                   # how far from the base the held corner gets on that path
        m = mid_at(fit)
        pts, _ = swing_path(S, m, E, float(f["blend"]), 0.01, over_end_point(m, E, f), f.get("end_blend"))
        return float(np.max(np.linalg.norm(pts[:, :2] - swing.base, axis=1)))

    fits = [1.0]
    if f.get("fit_to_reach", True):
        low, reach = float(f.get("fit_min", 0.4)), float(f.get("swing_reach", 0.42))
        if farthest(1.0) > reach and farthest(low) < reach:
            # stretched right out the arm creeps (near its reach's end small moves take big joint turns): the largest
            # swing that stays within fast_fold.swing_reach of the base
            high = 1.0
            for _ in range(12):
                mid = 0.5 * (low + high)
                low, high = (mid, high) if farthest(mid) <= reach else (low, mid)
            fits = [low]
        fits += [float(v) for v in np.arange(fits[-1] - 0.1, float(f.get("fit_min", 0.4)) - 1e-9, -0.1)]
    def timed(path_length, poses):
        return time_law(path_length, poses, float(f["duration"]), math.radians(float(f["max_joint_speed"])),
                        math.radians(float(f["max_joint_accel"])), float(f["path_accel"]))

    error = None
    for fit in fits:
        M = mid_at(fit)
        try:
            points, length, tilts, qs, swing_notes, slow_rise = _plan_swing(swing, arm, S, M, E, diag, pressed, f,
                                                                             start_tilt=grip_tilt)
        except RuntimeError as failure:
            error = error or failure
            continue
        times, cruise, met = timed(length, qs)
        if slow_rise and f.get("fit_to_reach", True) and times[-1] > float(f.get("fit_slower", 1.25)) * float(f["duration"]):
            # reached, but stretched out so far that it creeps: with the tilt as the reach asks, when that is quicker
            try:
                other = _plan_swing(swing, arm, S, M, E, diag, pressed, f, rise=False, start_tilt=grip_tilt)
                other_times = timed(other[1], other[3])
                if other_times[0][-1] < times[-1]:
                    points, length, tilts, qs, swing_notes, slow_rise = other
                    times, cruise, met = other_times
            except RuntimeError:
                pass
        if fit < 1.0:
            notes.append(f"NOTE the mid point fast_fold.mid asks for, ({M_asked[0]:.3f}, {M_asked[1]:.3f}), is "
                         f"{np.linalg.norm(M_asked[:2] - swing.base):.2f} m from the base: too far for a quick swing. "
                         f"Pulled in {np.linalg.norm(M_asked[:2] - M[:2]) * 100:.0f} cm towards the grabbed corner, to "
                         f"({M[0]:.3f}, {M[1]:.3f}): the cloth is folded where it lies")
        notes += swing_notes
        break
    else:
        raise error
    end = float(tilts[-1])
    if not met:
        notes.append(f"NOTE the joints' limits (fast_fold.max_joint_speed / max_joint_accel / path_accel) allow "
                     f"{times[-1]:.2f} s at the fastest, not fast_fold.duration {float(f['duration']):.2f} s")

    # nothing under the table: tipped over, a part of the gripper beside the held corner is lower than it
    every = max(1, len(qs) // 40)
    low = swing.lowest(qs[::every])
    beside = low - points[::every, 2]                    # the lowest point against the held point's own height
    hit = np.nonzero((low < -0.002) & (points[::every, 2] > 0.004))[0]
    if len(hit):
        i = int(hit[np.argmin(low[hit])])
        raise RuntimeError(f"{arm}: tipped over, the gripper would be {-low[i] * 1000:.0f} mm under the table "
                           f"{length[::every][i] * 100:.0f} cm along the swing: raise fast_fold.end_above (or mid.up)")
    if float(np.min(beside)) < -0.004:
        notes.append(f"tipped over, the gripper's lowest point is up to {-float(np.min(beside)) * 1000:.0f} mm under "
                     f"the held corner; never closer than {float(np.min(low[points[::every, 2] > 0.004])) * 1000:.0f} mm "
                     f"to the table once off it")

    # after the release: STRAIGHT UP from E in 1 cm steps, the gripper turned and tipped exactly as it is at E (each
    # pose from the one before), as far as the arm reaches up to fast_fold.lift. (Until 2026-11-26 this was ONE pose
    # at the top: the arm went there with every joint turning at its own rate, so the open jaws swung sideways and
    # the wrist turned on the way up, and caught the cloth just folded)
    lift, q_up = [], qs[-1]
    end_direction = swing.held(qs[-1])[2]
    for rise in np.arange(0.01, float(f["lift"]) + 1e-9, 0.01):
        q_next = swing.solve(E + np.array([0.0, 0.0, float(rise)]), end, end_direction, q_up)
        if q_next is None or float(np.max(np.abs(np.degrees(np.asarray(q_next) - np.asarray(q_up))))) > 20.0:
            break                                        # no further up like this (or only with a jump of the joints)
        lift.append(q_next)
        q_up = q_next
    if not lift:
        notes.append("no pose straight up from E: the arm goes home from there")
    elif len(lift) * 0.01 < float(f["lift"]) - 0.005:
        notes.append(f"straight up after the release only {len(lift)} cm (fast_fold.lift "
                     f"{float(f['lift']) * 100:.0f}): as far as the arm reaches there")

    # nor into the arm itself: with the cloth right beside the arm's base the gripper comes down into its shoulder
    gap = min(float(np.min(swing.self_gap([*above, *line], float(f["open_cmd"]) / 100.0))),
              float(np.min(swing.self_gap([*qs[::every], *lift], 0.0))))
    if gap < float(f.get("self_clearance", 0.005)):
        raise RuntimeError(f"{arm}: the gripper would come {'into' if gap < 0 else 'within'} {abs(gap) * 1000:.0f} mm "
                           f"of the arm's own base (the grabbed corner ({k.grab[0]:.3f}, {k.grab[1]:.3f}) is "
                           f"{np.linalg.norm(k.grab - swing.base) * 100:.0f} cm from it): the cloth lies too close "
                           f"beside the arm, lay it a hand further out")
    plan = FoldPlan(arm, k, S, M, E, diag, above, line, expected, points, length, tilts, qs, times, lift, notes)
    for text in plan.summary():
        log(f"  {text}")
    return plan


# ---------------------------------------------------------------------------------------------- the arm: streaming
def stream(robot, times, q, gripper, rate=50.0, on_tick=None, max_step_deg=None, start=None, blend_time=0.2,
           clock=time.perf_counter, sleep=time.sleep):
    """Play the timed joint path on the arm: one command every 1 / rate s holding q(t) [rad] at that moment, the
    gripper kept at `gripper`, to the path's end; nothing waits for the arm on the way. start: the pose [rad] the arm
    is really at (after the touch: a little off the planned first pose): the difference fades out over blend_time
    [s], so the first command is where the arm is. A late tick (the computer was busy) goes on from where the path
    was, slower, never with a jump. on_tick(observation): after every command (the views; it may raise to stop:
    the arm then holds its last command). max_step_deg: LeRobot's limit on one command's step from where the arm is
    (robot.config.max_relative_target), raised for the swing only: a fast joint trails its command by more than the
    usual 15 deg limit would allow. Returns the rows (t, the 5 commanded joints, the 5 measured joints) [s, deg]."""
    from hardware.arm import ARM_JOINTS, robot_arm
    from hardware.joint_offsets import correct_joint_position_deg, motor_position_deg

    arm = robot_arm(robot)
    times, q = np.asarray(times, float), np.asarray(q, float)
    offset = np.zeros(5) if start is None else np.asarray(start, float)[:5] - q[0]
    total, dt = float(times[-1]), 1.0 / float(rate)
    config = getattr(robot, "config", None)
    had = hasattr(config, "max_relative_target")
    before = getattr(config, "max_relative_target", None)
    if max_step_deg is not None and config is not None:
        config.max_relative_target = float(max_step_deg)
    rows = []
    try:
        tau, k = 0.0, 0
        t0 = last = clock()
        while True:
            fade = 1.0 - float(smoothstep(tau / blend_time)) if blend_time > 0 else 0.0
            now_q = np.array([np.interp(tau, times, q[:, j]) for j in range(5)]) + offset * fade
            action = {f"{name}.pos": motor_position_deg(name, math.degrees(v), arm)
                      for name, v in zip(ARM_JOINTS, now_q)}
            try:
                robot.last_arm_command = dict(action)
            except AttributeError:
                pass
            action["gripper.pos"] = float(gripper)
            robot.send_action(action)
            obs = robot.get_observation()
            rows.append((tau, *np.degrees(now_q),
                         *[correct_joint_position_deg(n, float(obs[f"{n}.pos"]), arm) for n in ARM_JOINTS]))
            if on_tick is not None:
                on_tick(obs)
            if tau >= total:
                return rows
            k += 1
            sleep(max(0.0, t0 + k * dt - clock()))
            now = clock()
            tau = min(total, tau + min(now - last, 2.0 * dt))
            last = now
            if now > t0 + (k + 1) * dt:                  # late: on from here at the same pace, no catching up
                t0, k = now, 0
    finally:
        if config is not None and max_step_deg is not None:
            if had:
                config.max_relative_target = before
            else:
                try:
                    del config.max_relative_target
                except AttributeError:
                    pass


def save_rows(run, plan, rows):
    """The swing as commanded and as the arm followed it, to the run's folder (fast_fold.csv): for tuning."""
    if run.out_dir is None:
        return
    import csv

    from hardware.arm import ARM_JOINTS

    try:
        with open(run.out_dir / "fast_fold.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["# " + " | ".join(plan.summary())])
            w.writerow(["t_s", *[f"cmd_{n}_deg" for n in ARM_JOINTS], *[f"real_{n}_deg" for n in ARM_JOINTS]])
            for row in rows:
                w.writerow([f"{row[0]:.4f}", *[f"{v:.2f}" for v in row[1:]]])
    except OSError as error:
        run.log(f"  (fast_fold.csv not saved: {error})")


# ---------------------------------------------------------------------------------------------- the steps
def pull_in(run, arm):
    """Step 2: drag the cloth to target_pose with this arm alone (workflow.drag_step: look, plan, drag, look again),
    at most fast_fold.max_drags drags, until it is within fast_fold.tolerance (m, deg). True when it is in place."""
    from games.cloth_folding.workflow import drag_step

    f = run.s["fast_fold"]
    tolerance = (float(f["tolerance"][0]), float(f["tolerance"][1]))
    return drag_step(run, "zone", target_for=lambda pose: target_pose(run.s, arm, pose.size), arms=(arm,),
                     tolerance=tolerance, limit=int(f["max_drags"]))


def close_on_cloth(run, arm, f, line, pressed, name):
    """The jaws closed ON THE CLOTH: all the way, until they meet. A cloth is 1-2 mm thick, so it is only held with
    the jaws shut; this close does NOT stop on the gripper's current or on a stall, as a block's grasp does (the jaw
    touching the table gave a current spike and the close stopped there, the jaws still open: 2026-11-26).
      * the gripper is told to close at fold.close_speed until it stands still at or below fold.grip_closed_below
        (0-100: shut on the cloth), at most fold.grip_timeout [s];
      * a jaw that stands still while it is more open than that is JAMMED on the table: the arm comes up its line 2 mm
        at a time (at most fold.grip_lift_max) and the jaw goes on closing;
      * the arm is held where it really is meanwhile, not pushed on into the table.
    The log says where the jaws ended and why. Returns (gripped, the gripper value to hold, the readings
    (s, position, mA), when it started)."""
    from games.cloth_folding.fold_half import send_pose
    from hardware.gripper import read_gripper_current_ma

    robot = run.robots[arm]
    shut = float(f.get("grip_closed_below", 12.0))
    speed = float(f["close_speed"])
    steps_max = int(round(float(f.get("grip_lift_max", 0.008)) / 0.002))
    here = np.asarray(run.read_q(robot), float)          # where the arm really is (pressed): held there
    at = int(np.argmin([float(np.max(np.abs(np.asarray(q, float)[:5] - here[:5]))) for q in line]))
    q_hold, lifted = here, 0
    position = float(robot.get_observation()["gripper.pos"])
    commanded, trace, history, reason = position, [], [], "timeout"
    started = last = time.monotonic()
    last_lift = started
    while time.monotonic() - started < float(f.get("grip_timeout", 3.0)):
        run.check()
        now = time.monotonic()
        commanded = max(0.0, commanded - speed * (now - last))
        last = now
        send_pose(robot, q_hold, commanded)
        time.sleep(0.04)
        position = float(robot.get_observation()["gripper.pos"])
        trace.append((round(time.monotonic() - started, 3), round(position, 2), round(read_gripper_current_ma(robot), 1)))
        history.append(position)
        still = len(history) > 5 and history[-6] - position < 0.5
        if still and position <= shut and commanded <= max(position - 2.0, 0.0):
            reason = "shut on the cloth" if position > 1.5 else "shut; nothing felt between the jaws"
            break
        if still and position > shut and commanded < position - 4.0 and time.monotonic() - last_lift > 0.25:
            if lifted >= steps_max or at - lifted - 1 < 0:
                reason = "jammed open"
                break
            lifted += 1                                  # jammed on the table: up 2 mm, the jaw goes on closing
            q_hold = np.asarray(line[at - lifted], float)
            last_lift = time.monotonic()
            history.clear()
    gripped = position <= shut                           # (a thin cloth can read as low as 1-2: still shut)
    hold = max(position - float(f.get("grip_squeeze", 6.0)), 0.0)
    send_pose(robot, q_hold, hold)
    run.moved(arm, q_hold, hold)
    run.log(f"  {arm}: {name}: the jaws closed to {position:.0f} of 100 ({reason})"
            + (f"; the arm came up {lifted * 2} mm to free the jaw" if lifted else "")
            + ("" if gripped else "  <-- NOT shut on a cloth"))
    time.sleep(float(f["grip_dwell"]))                   # the grip settles before anything moves
    return gripped, hold, trace, started


def fold(run, arm, plan):
    """Steps 3 to 5 on the arm: over the corner, down onto it (current), close, the swing, open, lift, home."""
    from games.cloth_folding.fold_half import Grip, send_pose
    from games.cloth_folding.workflow import follow, home, touch
    from hardware.gripper import GRIP_CURRENT_MA, close_gripper_with_current_feedback

    f = settings(run.s)
    robot, k = run.robots[arm], plan.corners
    open_cmd = float(f["open_cmd"])
    with run.lock:
        _show(run, arm, Grip(arm, k.grab, k.end, plan.direction), plan.E[:2], plan.S[:2])
    run.views.add_path(arm, [p for p in plan.points])
    try:
        run.step(arm, "fast fold: over the corner, wrist turned 45 deg, gripper open")
        run.touched()
        follow(run, arm, plan.above, open_cmd, precise=False)
        run.step(arm, "fast fold: fixed finger onto the corner (current)")
        pressed, _, _ = touch(run, arm, plan.line, float(f["press_depth"]), 0.002, label="fast fold grip",
                              expected=plan.expected)
        time.sleep(float(f["press_dwell"]))              # pressed into the cloth and still before closing
        run.step(arm, "fast fold: closing (current)")
        ok, hold, trace, started = close_on_cloth(run, arm, f, plan.line, pressed, "fast fold")
        for t, _, ma in trace:
            run.currents.add(arm, "grip", {"gripper": ma}, GRIP_CURRENT_MA, at=started + t)
        run.currents.event(arm, "gripped" if ok else "grip: nothing")
        if not ok:
            run.log(f"  {arm}: WARNING the gripper closed on nothing: swinging anyway")
        run.check()
        run.step(arm, f"fast fold: the swing, {plan.duration:.2f} s, no stop")
        rows = stream(robot, plan.times, plan.q, hold, rate=float(f["rate"]), on_tick=run.feedback(arm),
                      max_step_deg=float(f["max_step_deg"]), start=run.read_q(robot))
        save_rows(run, plan, rows)
        behind = np.abs(np.asarray([r[1:6] for r in rows]) - np.asarray([r[6:11] for r in rows]))
        run.log(f"  {arm}: the swing took {rows[-1][0]:.2f} s of path in {len(rows)} commands; the arm trailed them "
                f"by up to {float(behind.max()):.0f} deg, {float(behind[-1].max()):.0f} deg at the last one")
        run.step(arm, "fast fold: at the far corner, opening")
        end_q = plan.q[-1]
        until = time.monotonic() + float(f["settle"])    # the arm arrives (it trails its commands a little)
        while time.monotonic() < until:
            run.check()
            send_pose(robot, end_q, hold)
            time.sleep(0.02)
        for i in range(1, 11):
            send_pose(robot, end_q, hold + (open_cmd - hold) * i / 10)
            time.sleep(float(f["open_time"]) / 10)
        run.moved(arm, end_q, open_cmd)
        run.currents.event(arm, "released")
        run.step(arm, "fast fold: lift, home")
        if plan.lift:
            follow(run, arm, plan.lift, open_cmd, precise=False)
        home(run, arm)
        run.step(arm, "waiting")
    finally:
        with run.lock:
            _unshow(run, arm)


def _show(run, arm, grip, target, finger):
    """This arm's grip, target and finger point drawn (the other arm's, working at the same time, kept). Called
    with run.lock held."""
    for key, value in (("grips", grip), ("targets", target), ("fingers", finger)):
        run.shared.setdefault(key, {})[arm] = value
    run.shared["fixed_view"] = run.seen_view             # the points drawn as they were seen: they do not move


def _unshow(run, arm):
    """This arm's points no longer drawn (the other arm's kept). Called with run.lock held."""
    for key in ("grips", "targets", "fingers"):
        run.shared.setdefault(key, {}).pop(arm, None)
    if not run.shared.get("grips"):
        run.shared["fixed_view"] = None


def straight_drag(run, arm, pose, vector, lead, label, stay=False, over=None, press=None):
    """One drag in a straight line, nothing else (no planner, no check after): the closed fingertip pressed on the
    cloth lying as `pose` (drag.Pose), on the line through its middle along `vector` (TABLE xy [m]), `lead` in from
    the edge it moves towards (it pulls, it does not push), and drawn along `vector`. As far as the arm reaches of it.
    stay: the arm lifts off after it but does not go home (the next drag follows at once). over: the arm first
    goes to this high [m] straight over the press point and comes down from there (it comes across from another
    cloth: not low over the table on the way). True when dragged."""
    from games.cloth_folding.drag import DragPlan, Pose
    from games.cloth_folding.workflow import do_drag, drag_motion

    vector = np.asarray(vector, float)
    length = float(np.linalg.norm(vector))
    if length < 1e-6:
        return False
    u = vector / length
    ca, sa = math.cos(pose.angle), math.sin(pose.angle)
    reach = min((float(pose.size[i]) / 2) / max(abs(float(u @ ax)), 1e-6)
                for i, ax in enumerate((np.array([ca, sa]), np.array([-sa, ca]))))
    press = np.asarray(pose.centre, float) + u * max(0.0, reach - float(lead)) if press is None \
        else np.asarray(press, float)                        # (press: where to press, given by the caller)
    far = float(np.linalg.norm(press - base_xy(arm)))
    if far > float(run.s["fast_fold"].get("press_reach", 0.43)):
        # further than the arm presses: said at once. The search for a pose there ran for seconds in this arm's
        # thread, and the camera's looks stood still meanwhile (a look took 9.7 s, and the other arm, with no
        # picture in 15 s, took its cloths for gone: 2026-11-26)
        run.log(f"  {label}: not done (the press point ({press[0]:.3f}, {press[1]:.3f}) is {far * 100:.0f} cm from "
                f"{arm}'s base: out of reach)")
        return False
    n = max(2, int(round(length / 0.01)) + 1)
    path = press[None, :] + vector[None, :] * np.linspace(0.0, 1.0, n)[:, None]
    plan = DragPlan(arm, press.copy(), path, pose, Pose(pose.centre + vector, pose.angle, pose.size), 0.0)
    run.log(f"  {label}: pressed at ({press[0]:.3f}, {press[1]:.3f}), straight {length * 100:.0f} cm to "
            f"({path[-1][0]:.3f}, {path[-1][1]:.3f})")
    run.stay_after_drag = bool(stay)
    try:
        motion = plan_drag(run, plan)
        if over:
            from games.cloth_folding.fold_half import contact_height
            from games.cloth_folding.workflow import follow

            ik, q = run.iks[arm], np.asarray(motion[0][-1], float)
            p, direction = ik.fk(q)
            for h in (float(over), 0.75 * float(over), 0.5 * float(over)):
                high = ik.solve(np.array([p[0], p[1], contact_height(run.s) + h]), direction, q, quick=True)
                if high is not None:
                    run.step(arm, f"{label}: across, {h * 100:.0f} cm over the press point")
                    follow(run, arm, [high], 0.0, precise=False)
                    break
        do_drag(run, plan, motion, label)
    except RuntimeError as error:
        run.log(f"  {label}: not done ({error})")
        return False
    finally:
        run.stay_after_drag = False
    return True


def pull_straight(run, arm, cloth=None, over=None, full=False):
    """One straight drag of the cloth towards the arms' side (TABLE -x), nothing else: no planner, no squaring up, no
    look to check and no second drag. Pressed on the cloth's centre line fast_fold.pull_lead in from its near edge
    and drawn straight back until that edge is fast_fold.pull_near_edge inside the tape; the cloth keeps its place
    sideways and its turn. cloth: as it was seen before (no look now: the arm may be over the table). True when
    dragged."""
    from games.cloth_folding.drag import pose_from_corners
    from games.cloth_folding.workflow import target_rectangle

    f = run.s["fast_fold"]
    cloth = run.static_cloth("pull: where is it") if cloth is None else cloth
    pose = pose_from_corners(cloth.corners_table)
    near_now = float(np.min(np.asarray(cloth.corners_table, float)[:, 0]))
    want = target_pose(run.s, arm, pose.size)
    edge = (f.get("pull_near_edge_by_arm") or {}).get(arm, f.get("pull_near_edge"))   # this arm's own, if set
    back = near_now - (float(want.centre[0] - want.size[0] / 2) if edge is None
                       else float(target_rectangle(run.s)[0]) + float(edge))
    # sideways too, in the same straight line, only when it lies far to the side of where the arm folds (the outer
    # cloth after its sweep: straight back alone left it out of the fold's reach)
    side = float(want.centre[1]) - float(pose.centre[1])
    far_aside = abs(side) >= float(f.get("pull_sideways_over", 0.15))
    if far_aside and f.get("outer_y") is not None and float(base_xy(arm)[1]):
        # a cloth brought in from the side ends with its middle fast_fold.outer_y from the table's middle line,
        # where the inner cloth was folded, not in front of the arm's base: there its outer corner lay on the
        # quarter parked beside it, and the gripper took both (2026-11-26)
        side = math.copysign(float(f["outer_y"]), float(base_xy(arm)[1])) - float(pose.centre[1])
    if not far_aside and not full:
        # ... else straight back, and a little OUTWARDS (pink to +y, blue to -y: fast_fold.pull_outward): the two
        # inner cloths end up that much further apart in the middle, where blue grips its corner right beside
        # pink's cloth (2026-11-26: pulled dead straight they lay close and its jaw caught the other cloth)
        by = float(base_xy(arm)[1])
        # (this arm's own value first: blue stays dead straight. Its fold puts the corner down beside its own base,
        # and 3 cm further out the gripper came within 3-5 mm of the base there: refused, the cloth left, 15:28)
        out = (f.get("pull_outward_by_arm") or {}).get(arm, f.get("pull_outward", 0.0))
        side = math.copysign(float(out or 0.0), by) if by else 0.0
    # full (another go after a fold that could not be done there): all the way to in front of the arm, out too
    vector = np.array([-back if full else -max(back, 0.0), side])
    if np.linalg.norm(vector) < float(f.get("pull_min", 0.03)):
        run.log(f"  pull: its near edge is already at x {near_now:.3f}: not moved")
        return False
    lead = float(f.get("pull_lead", 0.07))
    base = base_xy(arm)
    within = float(f.get("press_reach", 0.43)) - 0.02
    ca, sa = math.cos(pose.angle), math.sin(pose.angle)

    def edge_point(direction, inside):
        """The point of the cloth `inside` [m] in from its edge, from its middle towards `direction`."""
        d = np.asarray(direction, float) / max(float(np.linalg.norm(direction)), 1e-9)
        out = min((float(pose.size[i]) / 2) / max(abs(float(d @ ax)), 1e-6)
                  for i, ax in enumerate((np.array([ca, sa]), np.array([-sa, ca]))))
        return np.asarray(pose.centre, float) + d * max(0.0, out - inside)

    from games.cloth_folding.drag import Pose

    def two_legs(pose_, vector_, over_):
        """Sideways to its place, then straight back: each a straight drag pressed at the middle of the edge it
        moves towards (the second in the cloth's middle), so the cloth stays square. False: the sideways drag
        cannot be done from there."""
        run.motion_fraction = 1.0
        if not straight_drag(run, arm, pose_, np.array([0.0, vector_[1]]), lead, "pull (sideways)", stay=True,
                             over=over_):
            return False
        got = float(getattr(run, "motion_fraction", 1.0))
        there = Pose(np.asarray(pose_.centre, float) + np.array([0.0, vector_[1] * got]), pose_.angle, pose_.size)
        # the second drag pressed in the MIDDLE of the cloth (fast_fold.pull_back_lead in from its near edge,
        # 0.15 = the middle of a 30 cm cloth), not 7 cm from its edge: after the first drag the cloth does not
        # lie exactly where it is taken to (it trails the finger), and a press near the edge landed on its rim
        # or beside it: the finger lost it and left it behind (2026-11-26)
        # (where the sideways drag stopped short, at the end of the arm's reach, this second drag also takes it
        # the rest of the way sideways: pressed in the middle, it goes straight to its place)
        rest = np.array([vector_[0], vector_[1] * (1.0 - got)])
        if float(np.linalg.norm(rest)) >= 0.02:
            straight_drag(run, arm, there, rest, float(f.get("pull_back_lead", 0.15)), "pull (back)")
        return True

    aside = edge_point(np.array([0.0, vector[1]]), lead) if abs(vector[1]) > 1e-6 else np.asarray(pose.centre, float)
    if far_aside and f.get("pull_two_legs", True) and float(np.linalg.norm(aside - base)) > within:
        # too far out for the sideways drag (pushed away before the parking, or laid far): FIRST straight back,
        # pressed at the middle of its near edge, just far enough that the sideways drag is in reach; then sideways
        # and back as always. (Taken by its nearest corner in one slanted drag it came in turned 45 deg, and the
        # second fold could not see its far edge: 2026-11-26)
        near_edge = edge_point(np.array([-1.0, 0.0]), lead)
        step = next((d for d in np.arange(0.01, float(f.get("pull_first_back", 0.10)) + 1e-9, 0.01)
                     if float(np.linalg.norm(aside + np.array([-d, 0.0]) - base)) <= within), None)
        if step is not None and float(np.linalg.norm(near_edge - base)) <= float(f.get("press_reach", 0.43)):
            run.motion_fraction = 1.0
            if straight_drag(run, arm, pose, np.array([-float(step), 0.0]), lead, "pull (back into reach)", stay=True,
                             over=over):
                got = float(step) * float(getattr(run, "motion_fraction", 1.0))
                closer = Pose(np.asarray(pose.centre, float) + np.array([-got, 0.0]), pose.angle, pose.size)
                if two_legs(closer, np.array([vector[0] + got, vector[1]]), None):
                    return True
                return True                                  # (moved a little: the fold's own "pulled again" goes on)
        # not even its near edge in reach: by the point of the cloth nearest the arm, one straight drag
        nearest = edge_point(base - np.asarray(pose.centre, float), 0.05)
        return straight_drag(run, arm, pose, vector, lead, "pull (by its nearest part)", over=over, press=nearest)
    if far_aside and abs(vector[0]) >= 0.03 and f.get("pull_two_legs", True):
        # far to the side (the outer cloth): TWO straight drags, first sideways to its place, then straight back.
        # In one slanted drag the cloth swung round behind the finger and came to lie cornerwise (2026-11-26 15:17:
        # pink's outer cloth turned ~45 deg, its corner 14 cm from the base: the fold was refused three times)
        if two_legs(pose, vector, over):
            return True
        run.log("  pull: the sideways drag cannot be done from there: one slanted drag instead")
    return straight_drag(run, arm, pose, vector, lead, "pull", over=over)


def _pull_then_look_again(run, arm, why, full=False):
    """Drag the cloth towards the arm, then forget what was seen of it: the fold is planned from a look after the
    drag. fast_fold.pull_straight: one straight drag back and that is it (pull_straight); else the drag planner
    squares it up in place (pull_in), in up to fast_fold.max_drags drags."""
    if run.s["fast_fold"].get("pull_straight", True):
        run.phase(f"pull: {arm} draws the cloth straight back towards itself, one drag ({why})")
        moved = pull_straight(run, arm, full=full)
        run.touched()
        run.show_target(None)
        if hasattr(run.robots[arm], "twin"):
            time.sleep(1.5)
            run.touched()
        return bool(moved)
    else:
        run.phase(f"pull: {arm} drags the cloth towards itself, square, "
                  f"{float(run.s['fast_fold']['near_edge']) * 100:.1f} cm inside the tape ({why})")
        if not pull_in(run, arm):
            run.log("  fast fold: the cloth is not quite in place: folding it where it lies if the arm reaches")
    run.show_target(None)
    if hasattr(run.robots[arm], "twin"):
        time.sleep(1.5)
        run.touched()
    return True


_PLAN_IKS = {}                   # in a planning process: its own IK per arm


def _plan_job(kind, arm, s, corners, urdf_limits):
    """In a planning process: plan_fold ("fold") or plan_quarter ("quarter") for these corners. Returns ("ok", the
    plan, the log lines) or ("error", the exception's class name, its text, the log lines)."""
    import planning.ik
    from games.cloth_folding.fold_half import ArmIK

    planning.ik.ALLOW_URDF_LIMITS = bool(urdf_limits)
    if arm not in _PLAN_IKS:
        _PLAN_IKS[arm] = ArmIK(arm, s)
    ik = _PLAN_IKS[arm]
    ik.s = s
    lines = []
    try:
        out = (plan_fold if kind == "fold" else plan_quarter)(ik, np.asarray(corners, float), arm, s, lines.append)
    except (RuntimeError, ValueError) as error:
        return "error", type(error).__name__, str(error), lines
    return "ok", out, lines


def _drag_job(arm, s, plan, turn, urdf_limits):
    """In a planning process: workflow.drag_motion for this drag. ("ok", the poses, how much of it the arm does, the
    fingers' turn used, the log lines) or ("error", its text, the log lines)."""
    from types import SimpleNamespace

    import planning.ik
    from games.cloth_folding.fold_half import ArmIK
    from games.cloth_folding.workflow import drag_motion

    planning.ik.ALLOW_URDF_LIMITS = bool(urdf_limits)
    if arm not in _PLAN_IKS:
        _PLAN_IKS[arm] = ArmIK(arm, s)
    ik = _PLAN_IKS[arm]
    ik.s = s
    lines = []
    shadow = SimpleNamespace(s=s, iks={arm: ik}, log=lines.append, finger_turn={} if turn is None else {arm: turn},
                             motion_fraction=1.0)
    try:
        motion = drag_motion(shadow, plan)
    except RuntimeError as error:
        return "error", str(error), lines
    return "ok", motion, float(shadow.motion_fraction), shadow.finger_turn.get(arm), lines


def plan_drag(run, plan):
    """workflow.drag_motion for a straight drag, in the arm's planning process when there is one (run.plan_pool):
    planned in the arm's own thread, a press point at the end of the reach was searched for up to 20 s there, and
    for that long the camera's looks and the OTHER arm's 50 Hz loop shared Python's one lock with it (a look took
    9.7 s; moves stuttered: 2026-11-26). The arm's thread only waits here."""
    from games.cloth_folding.workflow import drag_motion

    pool = getattr(run, "plan_pool", None)
    arm = plan.arm
    if not pool or arm not in pool:
        return drag_motion(run, plan)
    import concurrent.futures

    import planning.ik

    try:
        future = pool[arm].submit(_drag_job, arm, run.s, plan, getattr(run, "finger_turn", {}).get(arm),
                                  planning.ik.ALLOW_URDF_LIMITS)
    except Exception as error:                           # noqa: BLE001  (the pool is gone: planned here)
        run.log(f"  ({arm}: planning process not usable ({error}): the drag planned in the arm's own thread)")
        return drag_motion(run, plan)
    while True:
        run.check()
        try:
            status, *rest = future.result(timeout=0.2)
            break
        except concurrent.futures.TimeoutError:
            continue
        except concurrent.futures.process.BrokenProcessPool as error:
            run.log(f"  ({arm}: planning process died ({error}): the drag planned in the arm's own thread)")
            return drag_motion(run, plan)
    for line in rest[-1]:
        run.log(line)
    if status != "ok":
        raise RuntimeError(rest[0])
    motion, fraction, turn, _ = rest
    run.motion_fraction = fraction
    if not hasattr(run, "finger_turn"):
        run.finger_turn = {}
    if turn is not None:
        run.finger_turn[arm] = turn
    return motion


def _warm_job(arm, s, urdf_limits):
    """In a planning process, before the first move: the arm's model and IK loaded (the first plan then starts at
    once, and nothing is loading while the arms move)."""
    import planning.ik
    from games.cloth_folding.fold_half import ArmIK

    planning.ik.ALLOW_URDF_LIMITS = bool(urdf_limits)
    if arm not in _PLAN_IKS:
        _PLAN_IKS[arm] = ArmIK(arm, s)
    return True


def _plan(run, kind, arm, corners):
    """plan_fold / plan_quarter for this arm. With run.plan_pool (both arms at once) in a process of its own: planning
    in the arm's thread held Python's lock for up to ~0.7 s at a time, and the OTHER arm's 50 Hz motion loop stood
    still that long, mid move. The arm's thread only waits here (q is still checked)."""
    pool = getattr(run, "plan_pool", None)
    fn = plan_fold if kind == "fold" else plan_quarter
    began = time.monotonic()
    try:
        return _plan_in(run, kind, arm, corners, pool, fn)
    finally:                                             # in run.log: how long the arm stood still "thinking"
        run.log(f"  ({arm}: planning the {'first' if kind == 'fold' else 'second'} fold took "
                f"{time.monotonic() - began:.1f} s)")


def _plan_in(run, kind, arm, corners, pool, fn):
    if pool is None:
        return fn(run.iks[arm], corners, arm, run.s, run.log)
    import concurrent.futures

    import planning.ik

    try:
        future = pool[arm].submit(_plan_job, kind, arm, run.s, np.asarray(corners, float),
                                  planning.ik.ALLOW_URDF_LIMITS)
    except Exception as error:                           # noqa: BLE001  (the pool is gone: plan here)
        run.log(f"  ({arm}: planning process not usable ({error}): planned in the arm's own thread)")
        return fn(run.iks[arm], corners, arm, run.s, run.log)
    while True:
        run.check()
        try:
            status, *rest = future.result(timeout=0.2)
            break
        except concurrent.futures.TimeoutError:
            continue
        except concurrent.futures.process.BrokenProcessPool as error:
            run.log(f"  ({arm}: planning process died ({error}): planned in the arm's own thread)")
            return fn(run.iks[arm], corners, arm, run.s, run.log)
    for line in rest[-1]:
        run.log(line)
    if status == "ok":
        return rest[0]
    raise (ValueError if rest[0] == "ValueError" else RuntimeError)(rest[1])


def run_fast_fold(run, arm=None, pull=None, pulled_before=0):
    """The whole fast fold with one arm (the steps in the module's notes). pull: True: the cloth is dragged into
    place first; False: it is folded where it lies; None: fast_fold.pull_first (false). Folded where it lies, a
    cloth the arm cannot fold there at all is left alone ("cannot plan"), or with fast_fold.pull_if_unreachable
    dragged into place once and planned again. Appends to run.results; True when the last look finds the cloth
    folded in half."""
    s = run.s
    arm = arm or s["fast_fold"].get("arm") or ARMS[0]
    if arm not in run.robots:
        raise RuntimeError(f"{arm} is not connected (fast_fold.arm / --arm)")
    name = "fast fold"
    pulled = bool(s["fast_fold"].get("pull_first", False)) if pull is None else bool(pull)
    # how often the cloth has been pulled, and how often it may be: a cloth that cannot be folded where a pull left it
    # (not seen flat, out of reach, too close) is pulled again, straight to in front of the arm, not given up
    pulls, tries = int(pulled) + int(pulled_before), int(s["fast_fold"].get("pull_tries", 99))
    looks = 0
    stuck = 0                    # pulls in a row that could not move the cloth

    def again(reason):
        """Pulled again and planned again: as often as it takes (fast_fold.pull_tries). It stops only when two pulls
        in a row could not move the cloth at all: the same cloth in the same place gets the same answer."""
        nonlocal pulls, looks, stuck
        if pulls >= tries or stuck >= 2 or not (pulls > 0 or s["fast_fold"].get("pull_if_unreachable", False)):
            return False
        pulls += 1
        run.log(f"  {name}: {reason}: pulled again ({pulls})")
        stuck = 0 if _pull_then_look_again(run, arm, reason, full=pulls > 1) else stuck + 1
        run.phase(f"fast fold: {arm} takes the near corner on its side, one move, no stop")
        looks = 0
        return True

    run.follow(None)
    run.show_target(None)
    if pulled:
        _pull_then_look_again(run, arm, "asked for: --pull / fast_fold.pull_first")
    run.phase(f"fast fold: {arm} takes the near corner on its side, one move, no stop"
              + ("" if pulled else " (the cloth folded where it lies)"))
    while True:
        cloth = run.static_cloth(f"{name}: the corners")     # the last look: the arm at home, the cloth untouched since
        corners = np.asarray(cloth.corners_table, float)
        k = fold_corners(corners, arm, s["fast_fold"].get("corner", "outer"), s["fast_fold"].get("end_corner", "far"))
        near = float(np.linalg.norm(k.grab - k.near_other))
        if near < float(s["fold1"]["min_near_edge"]):
            looks += 1
            if looks < 3:                                # a look that missed the cloth and took something else
                run.log(f"  {name}: what this look took has near corners {near * 1000:.0f} mm apart, not a cloth "
                        f"lying flat: looking again")
                time.sleep(0.5)
                run.follow(None)
                continue
            if again(f"not seen lying flat (near corners {near * 1000:.0f} mm apart)"):
                continue
            run.results.append((name, f"not flat: its near corners are {near * 1000:.0f} mm apart"))
            run.log(f"  {name}: the near corners are {near * 1000:.0f} mm apart: the cloth is not lying flat: "
                    f"not folding")
            return False
        try:
            plan = _plan(run, "fold", arm, corners)
            break
        except RuntimeError as error:
            if again(f"cannot fold it where it lies ({error})"):
                continue
            run.results.append((name, f"cannot plan: {error}"))
            run.log(f"  {name}: cannot plan the fold ({error})"
                    + ("" if pulls else "; fast_fold.pull_if_unreachable is off: not dragged into place"))
            return False
    fold(run, arm, plan)
    # folded, the cloth lies over the half with E on it (the edge E-3 is its outer edge): followed there
    lifted, stays = (k.grab + (k.far_own if np.allclose(k.end, k.near_other) else k.near_other)) / 2, (k.end + k.across) / 2
    run.target_xy = lifted + 0.75 * (stays - lifted)
    cloth = run.look(f"{name}: the result")
    done = cloth.state == "half"
    run.results.append((name, f"{cloth.state} {cloth.size_mm[0]:.0f} x {cloth.size_mm[1]:.0f} mm "
                              f"({'as wanted' if done else 'NOT half'})"))
    run.phase("done")
    return done


# ---------------------------------------------------------------------------------------------- the second fold
def quarter_settings(s):
    """The second fold's settings: the round's fold2 (fold_half, fold, fold2: the grip, straight up, the look at the
    top, the line down) with fast_fold.quarter's over them; the grip is at the edge's middle: no inset across."""
    from games.cloth_folding.workflow import fold_settings

    return {**fold_settings(s, "fold2"), "inset_across": 0.0, **(s["fast_fold"].get("quarter") or {})}


def edge_grip(corners_table, arm):
    """The second fold's grip on a cloth folded in half (its four corners in order round it, 4 x 2 TABLE): the MIDDLE
    of the short edge nearest the arm's base is taken and put on the middle of the opposite short edge; the jaws
    close along the long side. Returns (Grip: corner = the near edge's middle, target = the far edge's middle, the
    far edge's two corners 2 x 2, (long, short) [m])."""
    from games.cloth_folding.fold_half import Grip

    c = np.asarray(corners_table, float)[:, :2]
    if c.shape != (4, 2):
        raise ValueError("four corners (x, y) are needed")
    lengths = [float(np.linalg.norm(c[(i + 1) % 4] - c[i])) for i in range(4)]
    first = 0 if lengths[0] + lengths[2] <= lengths[1] + lengths[3] else 1     # the short sides: first and first + 2
    sides = [(first, (first + 1) % 4), ((first + 2) % 4, (first + 3) % 4)]
    base = base_xy(arm)
    near, far = sorted(sides, key=lambda ij: float(np.linalg.norm((c[ij[0]] + c[ij[1]]) / 2 - base)))
    near_mid, far_mid = (c[near[0]] + c[near[1]]) / 2, (c[far[0]] + c[far[1]]) / 2
    short = (lengths[first] + lengths[(first + 2) % 4]) / 2
    long = (lengths[(first + 1) % 4] + lengths[(first + 3) % 4]) / 2
    return Grip(arm, near_mid, far_mid, unit(far_mid - near_mid)), c[list(far)].copy(), (long, short)


def half_target_pose(s, arm, size=None):
    """Where the half is dragged for the second fold when the arm cannot do it where it lies (drag.Pose, TABLE): its
    long side pointing away from the arms (its short edge along the tape), its near edge quarter.near_edge inside the
    tape's inner near edge, its centre line quarter.offset from the arm's base line towards the table's middle
    (straight in front of the base the grip would be too close to the arm, and the arm cannot go straight up
    there), kept fast_fold.side_edge inside the side tape. size: (long, short) [m] as seen."""
    from games.cloth_folding.drag import Pose
    from games.cloth_folding.workflow import target_rectangle

    f = s["fast_fold"]
    q = f.get("quarter") or {}
    side = float(s["cloth"]["side"])
    long, short = (side, side / 2) if size is None else (float(size[0]), float(size[1]))
    x0, _, y0, y1 = target_rectangle(s)
    by = float(base_xy(arm)[1])
    y = by - math.copysign(float(q.get("offset", 0.17)), by if by else 1.0)
    room = float(f["side_edge"]) + short / 2
    y = float(np.clip(y, y0 + room, y1 - room))
    near_edge = q.get("near_edge")
    return Pose(np.array([x0 + float(f["near_edge"] if near_edge is None else near_edge) + long / 2, y]), 0.0,
                (long, short))


def half_after(k: Corners):
    """The four corners (in order round it, 4 x 2 TABLE) of the half the first fold leaves when it comes out exactly:
    the half of the cloth that E lies on (end_corner near: corners 2, 3 and the middles of 3-4 and 1-2; far: 4, 3 and
    the middles of 2-3 and 1-4)."""
    if np.allclose(k.end, k.near_other):
        return np.array([k.near_other, k.across, (k.across + k.far_own) / 2, (k.grab + k.near_other) / 2])
    return np.array([k.far_own, k.across, (k.near_other + k.across) / 2, (k.grab + k.far_own) / 2])


def plan_quarter(ik, corners_table, arm, s, log=print):
    """The second fold planned for a half with these corners, before anything moves: (the Grip, the far edge's two
    corners, the settings used, the poses: workflow.plan_fold's dict: above, line, lift, up, peak, rest, out,
    inward, finger). The round's own fold2 planner does the path (straight up over the grip to fold2.lift_height or as
    high as the arm reaches, then a line down onto the far edge), for this one arm at the edge's middle. ValueError:
    not a cloth folded in half; RuntimeError: the arm cannot do it there (out of reach, too close to its own base)."""
    from types import SimpleNamespace

    from games.cloth_folding.workflow import plan_fold as plan_edge_fold

    f = quarter_settings(s)
    grip, far, (long, short) = edge_grip(corners_table, arm)
    if short > float(f["max_near_edge"]) or long < float(f.get("min_long_ratio", 1.3)) * short:
        raise ValueError(f"{long * 1000:.0f} x {short * 1000:.0f} mm is not a cloth folded in half")
    centre = np.asarray(corners_table, float)[:, :2].mean(axis=0)
    # the far edge out of reach where the half lies: rather than moving the half, the held edge is put down a little
    # short of it (quarter.place_back_max, in 1.5 cm steps), as near the far edge as the arm reaches
    backs = [float(f.get("place_back", 0.0))]
    backs += [float(v) for v in np.arange(backs[0] + 0.015, float(f.get("place_back_max", backs[0])) + 1e-9, 0.015)]
    # FIRST with the quick reach test (quarter.quick_reach): where the far edge is out of reach, each put-down tried
    # in vain was a whole search of ~500 starts (5-15 s each, up to five of them: 2026-11-26 a second fold took
    # 79 and 84 s to plan). The quick test answers in a fraction of a second. It can call a place out of reach that
    # the full search would just reach: the edge is then put down 1.5 cm shorter than it might be. Only when the
    # quick way finds nothing at all, the full search as before
    quiet = SimpleNamespace(iks={arm: ik}, s=s, log=lambda *_a: None)
    loud = SimpleNamespace(iks={arm: ik}, s=s, log=log)
    start = 0
    if f.get("quick_reach", True):                           # how far the arm reaches, the quick way
        for i, back in enumerate(backs):
            try:
                plan_edge_fold(quiet, {arm: grip}, {**f, "place_back": back, "_quick_reach": True}, centre)
                start = i
                break
            except RuntimeError:
                continue
    p = None
    order = list(range(start, len(backs))) + list(range(start))      # from there on; the nearer ones last
    for n, i in enumerate(order):                                # the plan itself: the full search, as always
        back = backs[i]
        try:
            f = {**f, "place_back": back}
            p = plan_edge_fold(loud if n == 0 else quiet, {arm: grip}, f, centre)[arm]
            break
        except RuntimeError:
            if n == len(order) - 1:
                raise
    if back > backs[0]:
        log(f"  {arm}: the far edge is out of reach where the half lies: the held edge put down {back * 100:.1f} cm "
            f"short of it (not moved closer)")
    swing, rest = SwingIK(ik, s), p["rest"]
    gap = min(float(np.min(swing.self_gap([*p["above"], *p["line"]], float(f["open_cmd"]) / 100.0))),
              float(np.min(swing.self_gap([*p["lift"], *p["up"], *rest["down"], *rest["line"], *rest["lift"]], 0.0))))
    if gap < float(f.get("self_clearance", s["fast_fold"].get("self_clearance", 0.005))):
        raise RuntimeError(f"{arm}: the gripper would come {'into' if gap < 0 else 'within'} {abs(gap) * 1000:.0f} mm "
                           f"of the arm's own base (the edge's middle ({grip.corner[0]:.3f}, {grip.corner[1]:.3f}) is "
                           f"{np.linalg.norm(grip.corner - swing.base) * 100:.0f} cm from it)")
    log(f"  {arm}: the short edge's middle ({grip.corner[0]:.3f}, {grip.corner[1]:.3f}) -> the far edge's middle "
        f"({grip.target[0]:.3f}, {grip.target[1]:.3f}); never closer than {gap * 1000:.0f} mm to the arm's own base")
    return grip, far, f, p


def _bring_closer(run, arm, why):
    """The half cannot be folded where it lies (`why` ends with the planner's reason): ONE straight drag along its
    own long side, no planner and no squaring up (fast_fold.quarter.straight): too close to the arm (the gripper
    into its own base, or it cannot go straight up there) -> quarter.out_step further out; its far edge out of reach
    -> straight back until its near edge is quarter.near_edge inside the tape. quarter.straight false: the round's
    drag planner brings it to half_target_pose as before."""
    from games.cloth_folding.drag import pose_from_corners
    from games.cloth_folding.workflow import drag_step, target_rectangle

    q = run.s["fast_fold"].get("quarter") or {}
    if q.get("straight", True):
        cloth = run.static_cloth("closer: where is the half")
        grip, _, _ = edge_grip(cloth.corners_table, arm)
        pose = pose_from_corners(cloth.corners_table)
        # one straight line to the spot where the second fold plans (half_target_pose: quarter.near_edge inside the
        # tape, quarter.offset beside the arm's base line). Only in or out along its long side cannot do it: right
        # in front of the base the grip is into the arm's shoulder when near and the far edge out of reach when far
        # (2026-11-25, blue: out 4 cm -> out of reach, back 10 cm -> too close again)
        vector = np.asarray(half_target_pose(run.s, arm, pose.size).centre, float) - np.asarray(pose.centre, float)
        if np.linalg.norm(vector) < 0.02:
            run.log("  closer: the half is already on its spot: not moved")
            return False
        run.phase(f"closer: {arm} moves the half in one straight line {np.linalg.norm(vector) * 100:.0f} cm to "
                  f"beside its base line")
        moved = straight_drag(run, arm, pose, vector, float(q.get("lead", 0.05)), "closer")
        run.touched()
        return bool(moved)
    tolerance = q.get("tolerance", [0.03, 10.0])
    run.phase(f"closer: {arm} drags the half towards itself, its short edge along the tape ({why})")
    if not drag_step(run, "closer", target_for=lambda pose: half_target_pose(run.s, arm, pose.size), arms=(arm,),
                     tolerance=(float(tolerance[0]), float(tolerance[1])),
                     limit=int(q.get("max_drags", run.s["fast_fold"]["max_drags"]))):
        run.log("  quarter: the half is not quite in place: folding it where it lies if the arm reaches")
    run.show_target(None)
    if hasattr(run.robots[arm], "twin"):                 # the simulator's camera sees the drag's target drawn
        time.sleep(1.5)
        run.touched()
    return True


def park_quarter(run, arm, xy, index):
    """The finished quarter out of the way, to the arm's spot number `index` (fast_fold.both.park: [[x, |y|], ...], y
    on this arm's side of the table's middle): on the OUTER side of the arm, outside the tape, so the middle stays
    free for the next cloth. fast_fold.both.park_route back_first: first straight back towards the arms' side to the
    spot's x, then straight sideways to the spot (the straight line there would cross the corner of the outer cloth
    still lying beside it; between the arm's base and that cloth there is a lane about 18 cm wide); direct: one
    straight drag. A drag that stops short of its end is finished pressed at the quarter's far edge. No planner, no
    check. Returns where it should lie now (TABLE xy)."""
    from games.cloth_folding.drag import Pose

    both = run.s["fast_fold"].get("both") or {}
    spots = both.get("park") or []
    if not spots:
        return np.asarray(xy, float)
    x, y = spots[min(index, len(spots) - 1)]
    goal = np.array([float(x), math.copysign(float(y), float(base_xy(arm)[1]))])
    side = float(run.s["cloth"]["side"]) / 2
    lead = float(both.get("park_lead", 0.04))
    here = np.asarray(xy, float)
    legs = [goal]
    if str(both.get("park_route", "back_first")) == "back_first" and abs(float(goal[0] - here[0])) > 0.04:
        legs = [np.array([goal[0], here[1]]), goal]                  # back to the spot's x, then sideways
    run.phase(f"park: {arm} moves the quarter out of the way, to ({goal[0]:.2f}, {goal[1]:.2f}) outside its own side"
              + (" (back first, then sideways)" if len(legs) > 1 else ""))
    moved = False
    if both.get("park_speed"):                               # a finished quarter is dragged faster than a pull
        run.drag_speed = float(both["park_speed"])
    for n, to in enumerate(legs):
        last = n == len(legs) - 1
        if float(np.linalg.norm(to - here)) < 0.02:
            continue
        run.motion_fraction = 1.0
        done = straight_drag(run, arm, Pose(here, 0.0, (side, side)), to - here, lead, "park", stay=not last)
        part = float(getattr(run, "motion_fraction", 1.0)) if done else 0.0
        if float(np.linalg.norm(to - here)) * (1.0 - part) > 0.012:      # more than ~1 cm short of this leg's end
            here = here + (to - here) * part
            run.log(f"  park: {arm} got it {100 * part:.0f}% of the way: the rest pressed at its far edge")
            run.motion_fraction = 1.0
            if straight_drag(run, arm, Pose(here, 0.0, (side, side)), to - here, side - lead, "park (the rest)",
                             stay=not last):
                here = here + (to - here) * float(getattr(run, "motion_fraction", 1.0))
                done = True
        elif done:
            here = here + (to - here) * part
        moved = moved or done
        if not done:
            break
    run.drag_speed = None
    run.touched()
    return here if moved else np.asarray(xy, float)


def nudge_outer(view, arm, xy):
    """The outer cloth (still flat, at about xy) moved fast_fold.both.nudge_outer [m] further AWAY from the arms'
    side (TABLE +x) before the first quarter is parked beside it: pressed 7 cm in from its near edge, one short
    straight drag. Returns where it should lie now (xy unchanged when it was not moved)."""
    from games.cloth_folding.drag import pose_from_corners
    from games.cloth_folding.fold_half import cloth_xy

    step = float((view.s["fast_fold"].get("both") or {}).get("nudge_outer", 0.0) or 0.0)
    xy = np.asarray(xy, float)
    if step <= 0:
        return xy
    try:
        view.pin(xy)
        cloth = view.look("nudge: the outer cloth", wait=6.0)
    except RuntimeError as error:
        view.log(f"  nudge: the outer cloth not seen ({error}): not moved")
        view.pinned = None
        return xy
    pose = pose_from_corners(cloth.corners_table)
    here = cloth_xy(cloth)
    view.phase(f"nudge: {arm} moves its outer cloth {step * 100:.0f} cm further away, out of the parked quarter's way")
    press = np.asarray(pose.centre, float) + np.array([-(float(min(pose.size)) / 2 - 0.07), 0.0])
    moved = straight_drag(view, arm, pose, np.array([step, 0.0]), 0.07, "nudge", press=press)
    view.touched()
    view.pinned = None
    return here + np.array([step, 0.0]) if moved else here


def return_spot(run, arm, here):
    """Where a parked quarter is brought back to: a place INSIDE the tape, on this arm's side of the table (up to
    both.return_over_middle past the middle line), in the arm's reach, that overlaps none of the folded cloths
    already lying in the area (run.shared "laid": this arm's and the other's), or, where there is no such place,
    overlaps them least; of those, the shortest drag from `here`. TABLE xy."""
    from games.cloth_folding.workflow import target_rectangle

    both = run.s["fast_fold"].get("both") or {}
    side = float(run.s["cloth"]["side"]) / 2                 # a quarter's side
    half = side / 2 + 0.01
    x0, x1, y0, y1 = target_rectangle(run.s)
    base = base_xy(arm)
    sign = 1.0 if base[1] >= 0 else -1.0
    over = float(both.get("return_over_middle", 0.03))
    reach = float(both.get("return_reach", 0.38))
    with run.lock:
        laid = [np.asarray(p, float) for p in run.shared.get("laid", [])]
    best, best_key = None, None
    for x in np.arange(x0 + half, x1 - half + 1e-9, 0.02):
        for ay in np.arange(-over, min(abs(y0), abs(y1)) - half + 1e-9, 0.02):
            spot = np.array([float(x), sign * float(ay)])
            if float(np.linalg.norm(spot - base)) > reach or float(np.linalg.norm(spot - base)) < 0.16:
                continue
            overlap = sum(max(0.0, side + 0.01 - abs(spot[0] - q[0])) * max(0.0, side + 0.01 - abs(spot[1] - q[1]))
                          for q in laid)
            key = (round(overlap, 4), float(np.linalg.norm(spot - np.asarray(here, float))))
            if best_key is None or key < best_key:
                best, best_key = spot, key
    return best


def return_quarter(view, arm, parked_xy, colour):
    """A quarter parked outside the tape brought back INTO the area, at the end (fast_fold.both.return): found again by
    its colour, then two straight drags pressed in its middle, sideways first, then along x, to return_spot()."""
    from games.cloth_folding.drag import Pose
    from games.cloth_folding.fold_half import cloth_xy

    both = view.s["fast_fold"].get("both") or {}
    side = float(view.s["cloth"]["side"]) / 2
    here = np.asarray(parked_xy, float)
    size = (side, side)
    try:                                                     # where it really lies now, and how big it really is
        view.pin(here, colour)
        seen = view.look("return: where is the parked quarter", wait=6.0)
        here = cloth_xy(seen)
        short = min(float(v) for v in seen.size_mm) / 1000.0
        if 0.10 <= short <= 0.26:                            # (a quarter is seen 16-20 cm, not 15: pressed nearer its
            size = (short, short)                            # real edge, which is nearer the arm)
    except RuntimeError as error:
        view.log(f"  return: not seen again ({error}): taken to lie where it was parked")
    goal = return_spot(view, arm, here)
    if goal is None:
        view.log(f"  return: {arm} has no place in the area in its reach: the quarter stays where it is")
        view.pinned = None
        return here
    view.phase(f"return: {arm} brings its parked quarter back into the area, to ({goal[0]:.2f}, {goal[1]:.2f})")
    if both.get("park_speed"):
        view.drag_speed = float(both["park_speed"])
    # pressed near the edge it moves towards (the one facing the arena): the parked quarter lies at the end of the
    # arm's reach, its middle was out of reach ("no pose": 2026-11-26)
    lead = float(both.get("return_lead", 0.03))
    legs = [np.array([here[0], goal[1]]), goal]              # sideways in first, then along x
    for n, to in enumerate(legs):
        if float(np.linalg.norm(to - here)) < 0.02:
            continue
        view.motion_fraction = 1.0
        # pressed in its MIDDLE; only where the middle is out of the arm's reach, near its edge facing the arena
        if not straight_drag(view, arm, Pose(here, 0.0, size), to - here, max(size) / 2, "return",
                             stay=n < len(legs) - 1) and \
                not straight_drag(view, arm, Pose(here, 0.0, size), to - here, lead, "return (by its edge)",
                                  stay=n < len(legs) - 1):
            break
        here = here + (to - here) * float(getattr(view, "motion_fraction", 1.0))
    view.drag_speed = None
    view.touched()
    view.pinned = None
    with view.lock:
        view.shared.setdefault("laid", []).append(np.asarray(here, float).copy())
    return here


class _Touching:
    """The run as the second fold's touches see it: its own contact threshold (fast_fold.quarter.contact_ma) in a
    copy of the settings, everything else the run's (the other arm's touches keep theirs)."""

    def __init__(self, run, contact_ma):
        self._run = run
        own = {k: run.s["fast_fold"]["quarter"][k] for k in ("contact_fall_ma", "touch_slow_dt")
               if k in (run.s["fast_fold"].get("quarter") or {})}
        self.s = {**run.s, "fold_half": {**run.s["fold_half"], "contact_ma": float(contact_ma), **own}}

    def __getattr__(self, name):
        return getattr(self._run, name)


def fold_quarter(run, arm=None):
    """The second fold, half -> quarter, with ONE arm, the way the round's two arms do it (workflow.fold_step fold2):
    the middle of the half's short edge nearest the arm is gripped (the jaws along the long side, the fixed finger
    on the cloth), lifted straight up, the camera looks again at the top (the far edge's corners as they lie then:
    the check), a straight line down onto the far edge's middle, touch, open, lift, home; a last look says whether
    it is a quarter. A half the arm cannot fold where it lies (after a fold far out its far edge is out of reach) is
    dragged closer once first (fast_fold.quarter.pull_if_unreachable). Appends to run.results; True: a quarter."""
    from games.cloth_folding.fold_half import retarget, send_pose
    from games.cloth_folding.workflow import follow, home, plan_fold_rest, touch
    from hardware.gripper import GRIP_CURRENT_MA, close_gripper_with_current_feedback

    s = run.s
    arm = arm or s["fast_fold"].get("arm") or ARMS[0]
    if arm not in run.robots:
        raise RuntimeError(f"{arm} is not connected (fast_fold.arm / --arm)")
    q, name = s["fast_fold"].get("quarter") or {}, "quarter"
    pulled = 1 if q.get("pull_first", False) else 0      # how often the half was brought closer
    pulls = (1 + int(q.get("pull_retries", 99))) if q.get("pull_if_unreachable", True) else 0
    if pulled:
        _bring_closer(run, arm, "asked for: fast_fold.quarter.pull_first")
    run.phase(f"second fold: {arm} takes the middle of the half's short edge, straight up, a look, down onto the far edge")
    while True:
        cloth = run.static_cloth(f"{name}: the half's corners")
        try:
            grip, far, f, p = _plan(run, "quarter", arm, cloth.corners_table)
            break
        except ValueError as error:
            run.results.append((name, f"not folded: {error}"))
            run.log(f"  {name}: {error}: no second fold")
            return False
        except RuntimeError as error:
            if pulled < pulls:                           # not given up: brought closer and planned again, as often
                run.log(f"  {name}: cannot fold the half where it lies ({error}): bringing it closer "
                        f"({pulled + 1})")                   # as it takes; only a half that cannot be moved is left
                pulled += 1
                if _bring_closer(run, arm, f"the second fold cannot be done where it lies: {error}"):
                    continue
            run.results.append((name, f"cannot plan: {error}"))
            run.log(f"  {name}: cannot plan the second fold ({error})")
            return False
    ik, robot = run.iks[arm], run.robots[arm]
    open_cmd = float(f["open_cmd"])
    with run.lock:
        _show(run, arm, grip, grip.target, p["finger"])
    run.views.add_path(arm, [ik.frame(pose)[0] for pose in [*p["up"], *p["rest"]["down"]]])
    try:
        run.step(arm, f"{name}: over the edge's middle, gripper open")
        run.touched()
        follow(run, arm, p["above"], open_cmd, precise=False)
        run.step(arm, f"{name}: fixed finger onto the edge (current)")
        feel = _Touching(run, f["contact_ma"])           # stops on the table where its current says so
        pressed, _, _ = touch(feel, arm, p["line"], float(f["press_depth"]), 0.002, label=f"{name} grip",
                              expected=int(round(float(f["approach_height"]) / 0.002)))
        time.sleep(float(f["press_dwell"]))              # pressed into the cloth and still before closing
        run.step(arm, f"{name}: closing (current)")
        ok, _, trace, started = close_on_cloth(run, arm, f, p["line"], pressed, name)
        if not ok:
            run.log(f"  {arm}: WARNING the gripper closed on nothing: lifting anyway")
        for t, _, ma in trace:
            run.currents.add(arm, "grip", {"gripper": ma}, GRIP_CURRENT_MA, at=started + t)
        run.currents.event(arm, "gripped" if ok else "grip: nothing")
        run.moved(arm, pressed, 0.0)
        run.step(arm, f"{name}: straight up {float(f['lift_first']) * 100:.0f} cm, slowly")
        follow(run, arm, p["lift"], None, speed=float(f["lift_speed"]))
        run.step(arm, f"{name}: straight up to the top")
        follow(run, arm, p["up"], None, speed=float(f["speed"]))
        # at the top the arm stops and the camera looks again: the far edge's two corners from the cloth's SEGMENTED
        # outline in that look (as the round's fold2), the target their middle, the rest planned again from here
        run.step(arm, f"{name}: at the top, looking again")
        time.sleep(float(f["pause"]))
        target = np.asarray(grip.target, float)
        try:
            seen = run.look(f"{name}: the far edge (at the top)")
            held, taken, moved = [np.asarray(p["peak"], float)[:2]], [], []
            for old in far:
                new, found = retarget(old, seen, held=held, window=float(f["peak_window"]), view=run.seen_view,
                                      held_radius=float(f["held_radius"]), taken=taken)
                if found:
                    taken.append(new)
                    moved.append(new - old)
            if moved:                                    # both corners: their middle; one: the edge moved as it did
                target = target + np.mean(moved, axis=0)
                run.log(f"  {arm}: the far edge's middle from {len(moved)} corner(s) of the outline at the top "
                        f"({target[0]:.3f}, {target[1]:.3f}), {np.linalg.norm(np.mean(moved, axis=0)) * 1000:.0f} mm "
                        f"from the first look")
            else:
                run.log(f"  {arm}: WARNING no outline corner within {float(f['peak_window']) * 100:.0f} cm of the first "
                        f"look's far corners: going to the first look's far edge")
            run.save_look(f"{name}_top", seen, {arm: target})
        except RuntimeError as error:
            run.log(f"  {name}: WARNING {error}: the first look's far edge kept")
        with run.lock:
            run.shared.setdefault("targets", {})[arm] = target
        try:
            rest = plan_fold_rest(ik, np.asarray(p["peak"], float), target, grip.along, f, s, p["up"][-1], p["inward"])
        except RuntimeError as error:                    # the edge seen at the top is out of reach: the first look's
            run.log(f"  {arm}: {error}; going to the first look's far edge")
            rest = p["rest"]
        run.views.add_path(arm, [ik.frame(pose)[0] for pose in rest["down"]])
        run.step(arm, f"{name}: down onto the far edge (one move"
                      + {"fillet": ", level then rounded down", "line": ", a straight line"}.get(rest.get("path"), "") + ")")
        follow(run, arm, rest["down"], None, speed=float(f["speed"]))
        run.step(arm, f"{name}: touching the far edge (current)")
        placed, _, _ = touch(feel, arm, rest["line"], float(f["press_depth"]), 0.002, label=f"{name} place",
                             expected=int(round(float(f["place_above"]) / 0.002)))
        run.step(arm, f"{name}: opening gently")
        for i in range(1, 11):
            send_pose(robot, placed, open_cmd * i / 10)
            time.sleep(float(f["open_time"]) / 10)
        run.moved(arm, placed, open_cmd)
        run.currents.event(arm, "released")
        run.step(arm, f"{name}: lift, home")
        follow(run, arm, rest["lift"], open_cmd, precise=False)
        home(run, arm)
        run.step(arm, "waiting")
    finally:
        with run.lock:
            _unshow(run, arm)
    # folded, the cloth lies over its far half: the next look follows it there
    run.target_xy = np.asarray(grip.corner, float) + 0.75 * (np.asarray(grip.target, float) - grip.corner)
    cloth = run.look(f"{name}: the result")
    done = cloth.state == "quarter"
    run.results.append((name, f"{cloth.state} {cloth.size_mm[0]:.0f} x {cloth.size_mm[1]:.0f} mm "
                              f"({'as wanted' if done else 'NOT quarter'})"))
    run.phase("done")
    return done


def run_folds(run, arm=None, pull=None, first=True, second=None):
    """The whole flow with one arm: the fast fold (in half, where the cloth lies), then the second fold to a quarter
    (fold_quarter). first False (--quarter-only): the cloth is already folded in half; second: None =
    fast_fold.quarter.enabled, False (--half-only): the first fold only. True when the last fold done came out."""
    s = run.s
    apply_speeds(s)
    want = bool((s["fast_fold"].get("quarter") or {}).get("enabled", True)) if second is None else bool(second)
    if first:
        half = run_fast_fold(run, arm, pull)
        if not want:
            return half
        if not half:
            run.log("  the first fold did not leave a cloth folded in half: no second fold")
            return False
    else:
        run.follow(None)
    return fold_quarter(run, arm)


# ---------------------------------------------------------------------------------------------- both arms at once
class ArmView:
    """One arm's own view of the run, for both arms working at the same time: the cloth it works on (target_xy,
    colour, seen, the look it came from) is its own; everything else (the arms, IK, camera, log, results, the stop)
    is the shared run's. The Run methods that follow a cloth (look, static_cloth, touched) run on this view."""

    def __init__(self, run, arm):
        self._run, self.arm = run, arm
        self.target_xy, self.colour, self.seen, self.seen_view, self.last_result = None, None, None, None, None
        self.looks, self.pinned = 0, None
        self.fresh, self.reuse = None, False             # see since()

    def since(self):
        """The time of the picture this arm's last look used, while that picture is still good: this arm has not
        moved since it was taken (so its own cloths lie as they did). The next look may then use the same picture
        and need not wait for a new one: after a fold there were three looks in a row (the result, which cloth
        next, its corners), each waiting for a picture of its own. None: a new picture (also always without
        self.reuse, which only the two-arm round's arm_worker sets: in a --loop a person lays the cloth out again)."""
        if not self.reuse or self.fresh is None:
            return None
        with self.lock:
            moved = self.shared.get("moved_at", {}).get(self.arm, 0.0)
        return self.fresh if self.fresh > moved + 0.3 else None

    def __getattr__(self, name):                         # anything not the arm's own: the shared run's
        return getattr(self._run, name)

    def pin(self, xy, colour=None):
        """Work on the cloth at xy (TABLE) from now on: follow(None) (the fold's own "the next look picks one")
        comes back to it instead of picking any cloth on the table."""
        self.pinned = (np.asarray(xy, float).copy(), colour)
        self.follow(xy, colour)

    def follow(self, xy, colour=None):
        from games.cloth_folding.workflow import Run

        if xy is None and self.pinned is not None:
            xy, colour = self.target_xy if self.target_xy is not None else self.pinned[0], self.colour or self.pinned[1]
        Run.follow(self, xy, colour)

    def look(self, why, wait=15.0):
        from games.cloth_folding.workflow import Run

        return Run.look(self, why, wait, since=self.since())

    def static_cloth(self, why):
        from games.cloth_folding.workflow import Run

        return Run.static_cloth(self, why)

    def touched(self):
        self.seen = None

    def middle(self):
        return base_xy(self.arm)

    def save_look(self, why, cloth, targets=None):
        from games.cloth_folding.workflow import Run

        return Run.save_look(self, f"{self.arm.replace('follower_', '')} {why}", cloth, targets)


def cloth_kind(cloth, s):
    """flat, half or quarter by the cloth's size as seen (its sides against fold1.min_near_edge, 22 cm)."""
    long, short = sorted((float(v) / 1000.0 for v in cloth.size_mm), reverse=True)
    edge = float(s["fold1"]["min_near_edge"])
    return "flat" if short >= edge else "half" if long >= edge else "quarter"


def mine(cloth, arm):
    """Whether the cloth lies in front of this arm: its centre nearer this arm's base than the other's."""
    from games.cloth_folding.fold_half import cloth_xy

    xy = cloth_xy(cloth)
    return all(np.linalg.norm(xy - base_xy(arm)) <= np.linalg.norm(xy - base_xy(a)) for a in ARMS)


def survey(view, kind, avoid, wait=15.0, also=(), done_colours=(), again=3):
    """The cloths of this kind (flat / half) in front of view.arm in a fresh look, nearest its base first, none within
    fast_fold.both.exclude_radius of a point in `avoid` (cloths it has finished or given up). also: places (TABLE xy)
    where a cloth counts as this kind whatever its size (a first fold that came out badly: still a half to fold on).
    [(cloth, xy)]."""
    from games.cloth_folding.fold_half import cloth_xy

    radius = float((view.s["fast_fold"].get("both") or {}).get("exclude_radius", 0.10))
    started = time.monotonic()
    since = view.since() if hasattr(view, "since") else None     # the last look's picture, if the arm is still since
    asked = started if since is None else since - 1e-6
    while time.monotonic() - started < wait:
        view.check()
        res, taken, _, _ = view.views.looker.latest()
        if res is not None and taken is not None and taken > asked:
            view.fresh = taken
            found = []
            for c in res.cloths:
                xy = cloth_xy(c)
                here = any(np.linalg.norm(xy - np.asarray(a, float)) < 1.5 * radius for a in also)
                if getattr(c, "colour", None) in done_colours:    # finished (wherever it lies now, however it looks)
                    continue
                if mine(c, view.arm) and (cloth_kind(c, view.s) == kind or here) and \
                        all(np.linalg.norm(xy - np.asarray(a, float)) >= radius for a in avoid):
                    found.append((c, xy))
            return sorted(found, key=lambda cx: float(np.linalg.norm(cx[1] - base_xy(view.arm))))
        time.sleep(0.05)
    _, taken, took, error = view.views.looker.latest()
    view.log(f"  {view.arm}: no picture within {wait:.0f} s (looking for a {kind} cloth)"
                 + (f"; the last look took {took:.1f} s" if took else "") + (f"; {error}" if error else ""))
    if again > 0:                                            # a slow look is not "no cloth left": waited for again
        return survey(view, kind, avoid, wait, also, done_colours, again - 1)
    return []


def apply_speeds(s):
    """The fast fold's own speeds for the moves around the fold (fast_fold.motion: travel_speed, travel_accel, accel,
    drag_speed) put over the round's (motion, drag.speed) in this run's settings; a key left out keeps the round's."""
    m = s["fast_fold"].get("motion") or {}
    for key in ("travel_speed", "travel_accel", "travel_max_lag", "accel", "home_speed", "home_accel", "home_max_lag"):
        if m.get(key) is not None:
            s["motion"][key] = float(m[key])
    if m.get("drag_speed") is not None:
        s["drag"]["speed"] = float(m["drag_speed"])


def lift_clear(run, arm, height):
    """Straight up from where the arm is until the fingertips are `height` [m] over the table (less where it cannot
    reach that high), the gripper as it is: clear of the cloths before it crosses over to the next one. When no
    pose is found the shoulder is raised 20 deg instead."""
    from games.cloth_folding.fold_half import contact_height
    from games.cloth_folding.workflow import follow

    ik, robot = run.iks[arm], run.robots[arm]
    q = np.asarray(run.read_q(robot), float)
    p, direction = ik.fk(q)
    top = None
    for h in (height, 0.75 * height, 0.5 * height):
        top = ik.solve(np.array([p[0], p[1], contact_height(run.s) + h]), direction, q, quick=True)
        if top is not None:
            break
    if top is None:
        top = q.copy()
        top[1] -= math.radians(20.0)                     # shoulder_lift back: the whole arm up
    run.step(arm, f"lifting clear, {height * 100:.0f} cm")
    follow(run, arm, [top], None, precise=False)


def move_apart(view, arm):
    """Before anything is folded: the start row's cloths lie side by side and stick to one another. With two or more
    flat cloths in front of this arm, its OUTER one (the furthest from the table's middle) is swept out of the way
    the way the round's plan B did it (workflow.run_layout swing): the closed fingertip pressed on the cloth on the
    side it moves towards (fast_fold.both.apart_lead in from that edge: it pulls, it does not push), at most
    apart_radius from the arm's base, then one arc round the base by apart_swing degrees outwards, at
    apart_speed. It is ALWAYS done, with no planner and no check (the task is fixed); an arc the arm cannot reach
    to its end is done as far as it reaches. The arm does NOT go home after it. Returns (where the arc should have
    put the outer cloth, TABLE xy: it is folded last; the inner cloth (cloth, xy) as seen before the sweep: pulled
    back next, at once), or (None, None) when there was nothing to move."""
    from games.cloth_folding.drag import DragPlan, Pose, pose_from_corners
    from games.cloth_folding.workflow import do_drag, drag_motion

    both = view.s["fast_fold"].get("both") or {}
    swing = float(both.get("apart_swing", 50.0))
    who = arm.replace("follower_", "")
    flats = survey(view, "flat", [])
    if len(flats) < 2:
        view.log(f"{who}: {len(flats)} flat cloth(s) in front of it: nothing to move apart")
        return None, None
    cloth, xy = max(flats, key=lambda cx: abs(float(cx[1][1])))
    if swing <= 0:
        # apart_swing 0: the outer cloth is NOT swept aside (the cloths lie straight, with room): it stays where it
        # is and is folded last; the inner one is pulled back at once
        inner = min((cx for cx in flats if cx[0] is not cloth), key=lambda cx: abs(float(cx[1][1])))
        view.log(f"{who}: its outer cloth at ({xy[0]:.2f}, {xy[1]:.2f}) stays where it is (no sweep): folded last")
        return np.asarray(xy, float).copy(), inner
    base = base_xy(arm)
    out = math.copysign(1.0, float(xy[1]) if abs(float(xy[1])) > 1e-6 else float(base[1]))   # +y for pink, -y for blue
    turn = out * math.radians(swing)                     # round the base, away from the table's middle
    pose = pose_from_corners(cloth.corners_table)
    v = xy - base
    u = np.sign(turn) * np.array([-v[1], v[0]])          # the way the cloth moves at the start of the arc
    u /= max(float(np.linalg.norm(u)), 1e-9)
    ca, sa = math.cos(pose.angle), math.sin(pose.angle)
    reach = min((float(pose.size[i]) / 2) / max(abs(float(u @ ax)), 1e-6)
                for i, ax in enumerate((np.array([ca, sa]), np.array([-sa, ca]))))
    press = xy + u * max(0.0, reach - float(both.get("apart_lead", 0.07)))
    pv = press - base
    radius = float(np.linalg.norm(pv))
    limit = float(both.get("apart_radius", 0.37))
    if radius > limit:                                   # further out the arm cannot follow the arc
        pv, radius = pv * limit / radius, limit
    a0 = math.atan2(pv[1], pv[0])
    angles = np.linspace(a0, a0 + turn, max(8, int(abs(turn) * radius / 0.01)))
    path = np.array([base + radius * np.array([math.cos(a), math.sin(a)]) for a in angles])
    c, sn = math.cos(turn), math.sin(turn)
    moved = Pose(base + np.array([c * v[0] - sn * v[1], sn * v[0] + c * v[1]]), pose.angle + turn, pose.size)
    plan = DragPlan(arm, path[0].copy(), path, pose, moved, 0.0)
    view.phase(f"apart: {arm} sweeps its outer cloth {swing:.0f} deg round its base, out of the way")
    view.log(f"  {who}: pressed at ({path[0][0]:.2f}, {path[0][1]:.2f}), {radius * 100:.0f} cm from its base; the "
             f"cloth's middle ({xy[0]:.2f}, {xy[1]:.2f}) -> about ({moved.centre[0]:.2f}, {moved.centre[1]:.2f})")
    view.pin(xy, cloth.colour)
    where = np.asarray(moved.centre, float).copy()
    inner = min((cx for cx in flats if cx[0] is not cloth), key=lambda cx: abs(float(cx[1][1])))
    view.drag_speed = float(both.get("apart_speed", view.s["drag"].get("swing_speed", view.s["drag"]["speed"])))
    view.stay_after_drag = True                          # not home after it: straight on to the inner cloth's pull
    try:
        do_drag(view, plan, drag_motion(view, plan), "apart")
    except RuntimeError as error:
        view.log(f"{who}: WARNING the sweep of its outer cloth cannot be reached ({error}): left where it lies")
        where = np.asarray(xy, float).copy()
    finally:
        view.drag_speed = None
        view.stay_after_drag = False
    try:                                                 # up and clear before crossing over to the inner cloth
        lift_clear(view, arm, float(both.get("apart_lift", 0.10)))
    except RuntimeError as error:
        view.log(f"{who}: no lift after the sweep ({error})")
    view.pinned = None
    view.show_target(None)
    view.log(f"{who}: its outer cloth now about ({where[0]:.2f}, {where[1]:.2f}): folded last")
    return where, inner


def arm_worker(run, arm, first=True, second=None, pull=False):
    """One arm on its own. With two or more flat cloths in front of it (the start row) its outer one is first moved
    a small step out (move_apart); then the others are folded fully, and last the outer one is pulled in front of
    the arm and folded fully. Each round: every flat cloth in front of it folded in half where it lies
    (run_fast_fold), nearest first; then every half in front of it brought closer (fast_fold.quarter.offset beside its base line) and folded
    to a quarter (fold_quarter). It never waits for the other arm. Returns {"half": n, "quarter": n, "skipped": n}."""
    from games.cloth_folding.workflow import StopRequested

    s = run.s
    apply_speeds(s)
    view = ArmView(run, arm)
    view.reuse = True                                    # looks in a row without a move between them: one picture
    want = bool((s["fast_fold"].get("quarter") or {}).get("enabled", True)) if second is None else bool(second)
    tries = int((s["fast_fold"].get("both") or {}).get("max_cloths", 4))
    halves, quarters, skipped, later = [], [], [], []
    again = []                                           # where a fold failed once: that cloth is tried once more
    parked = []                                          # (where, colour) of the quarters moved out of the tape
    finished = set()                                     # the colours of the cloths folded to a quarter: never taken
                                                         # again (2026-11-26 15:19: blue's parked quarter, come half
                                                         # open away from its spot, was taken for a half)
    open_halves = []                                     # halves made and not yet folded on: never taken as flat
    sloppy = []                                          # ... those whose first fold came out badly (see below)
    who = arm.replace("follower_", "")
    pull_later = bool((s["fast_fold"].get("both") or {}).get("pull_in_after", True))
    stages = ([("flat", "half")] if first else []) + ([("half", "quarter")] if want else [])
    try:
        # the start row: the outer cloth a small step out first, then the inner one folded fully (half, quarter),
        # then the outer one pulled in front of the arm and folded fully
        outer, inner = move_apart(view, arm) if first else (None, None)
        prepulled = False
        if inner is not None and s["fast_fold"].get("pull_first", False):
            # straight from the sweep to the inner cloth's pull (as it was seen before the sweep), then home
            view.pin(inner[1], inner[0].colour)
            view.phase(f"pull: {arm} draws its inner cloth straight back towards itself, one drag")
            pull_straight(view, arm, inner[0], over=float((s["fast_fold"].get("both") or {}).get("apart_lift", 0.15)))
            view.touched()
            view.pinned = None
            prepulled = True
        rounds = [([outer], bool(pull)), ([], True)] if outer is not None else [([], bool(pull))]
        retries = int((s["fast_fold"].get("both") or {}).get("retries", 99))
        for kept, dragged in rounds:
            if not kept and outer is not None and later:
                # the inner cloth still lies unfolded in front of the arm: the outer one would be pulled ONTO it
                # (2026-11-25: both were spoilt: the pulled one's fold missed, the one under it was rumpled)
                run.log(f"{who}: its inner cloth was left unfolded in front of it: the outer one is NOT pulled onto "
                        f"it (it stays where it is)")
                break
            if not kept and outer is not None and skipped:
                # a cloth it had to give up (a half whose second fold could not be planned) is not the end of this
                # arm's round: it is moved out of the way like a finished quarter, and the outer cloth is done.
                # (2026-11-26 21:40: blue's half lay there, "left"; blue stood still for the rest of the round)
                for left_at in list(skipped):
                    if not parked:
                        rounds[0][0][:] = [nudge_outer(view, arm, k) for k in rounds[0][0]]
                    run.log(f"{who}: the cloth left at ({left_at[0]:.3f}, {left_at[1]:.3f}) is moved out of the way; "
                            f"its outer cloth is done all the same")
                    parked.append((park_quarter(view, arm, left_at, len(parked)).copy(), None))
            if not kept and outer is not None:
                # the second cloth is folded from the corner towards the table's MIDDLE (fast_fold.second_corner
                # inner): its outer corner lies right beside the cloth parked there, and the gripper took both
                which = str(s["fast_fold"].get("second_corner", "inner"))
                if which == "inner":
                    which = "right" if float(base_xy(arm)[1]) >= 0 else "left"
                view.s = {**s, "fast_fold": {**s["fast_fold"], "corner": which,
                                             "outer_y": s["fast_fold"].get("second_outer_y", s["fast_fold"].get("outer_y"))}}
            if not kept and outer is not None:
                run.log(f"{who}: now its outer cloth: pulled in front of it, then folded")
            for kind, into in stages:
                    # dragged in front of the arm before the first fold (fast_fold.pull_first: folded from far out the
                # grip is less accurate); always for the outer cloth's round
                dragging = dragged or bool(s["fast_fold"].get("pull_first", False))
                for _ in range(2 * tries):
                    # (the halves still lying as halves, not every place one was ever made: the outer cloth is
                    # pulled to where the inner one's half lay, by then a parked quarter, and a flat cloth still
                    # there after a missed fold was not seen)
                    todo = survey(view, kind, [*quarters, *skipped, *later, *(open_halves if kind == "flat" else [])],
                                  also=sloppy if kind == "half" else (), done_colours=finished)
                    if kind == "flat":
                        # not the outer cloth, kept for last (a FLAT cloth where it was seen). Only among the flat
                        # ones: a half made right beside it is not it (2026-11-26 15:09: blue's half lay 19.5 cm
                        # from its outer cloth's middle, was taken for it and never got its second fold)
                        todo = [cx for cx in todo if all(np.linalg.norm(cx[1] - k) >= 0.20 for k in kept)]
                    if not todo and later:
                        run.log(f"{who}: now the {len(later)} cloth(s) it could not fold where they lay: dragged in first")
                        later, dragging = [], True
                        continue
                    if not todo:
                        run.log(f"{who}: no {kind} cloth left in front of it")
                        break
                    cloth, xy = todo[0]
                    run.log(f"{who}: the {kind} cloth at ({xy[0]:.3f}, {xy[1]:.3f}) -> {into}"
                            + (f" ({len(todo) - 1} more after it)" if len(todo) > 1 else ""))
                    view.pin(xy, cloth.colour)
                    move_failed = False
                    try:
                        marks = len(run.results)
                        ok = run_fast_fold(view, arm, dragging and not prepulled, int(prepulled)) if into == "half" \
                            else fold_quarter(view, arm)
                        prepulled = False
                    except StopRequested:
                        raise
                    except RuntimeError as error:
                        run.log(f"{who}: {into} fold failed: {error}")
                        ok = False
                        move_failed = True
                        try:                             # a move did not arrive: open, home, so the next look is clear
                            from games.cloth_folding.workflow import home

                            home(view, arm, float(settings(s)["open_cmd"]))
                            view.touched()
                        except StopRequested:
                            raise
                        except Exception as problem:     # noqa: BLE001
                            run.log(f"{who}: could not go home after it ({problem})")
                    where = np.asarray(view.target_xy if view.target_xy is not None else xy, float).reshape(-1, 2)[0]
                    refused = any(str(text).startswith("cannot plan") for _, text in run.results[marks:])
                    tried = sum(1 for a in again if np.linalg.norm(np.asarray(xy, float) - a) <= 0.10)
                    # tried again ONLY when the cloth is as it was: a move did not arrive (nothing was folded), or
                    # the look after a first fold still finds it lying FLAT (the grip missed it). A fold that was
                    # made but came out badly is not folded a second time (that made a mess of the half)
                    still_flat = into == "half" and any(str(text).startswith("flat ") for _, text in run.results[marks:])
                    if not ok and not refused and (move_failed or still_flat) and tried < retries:
                        again.append(np.asarray(xy, float).copy())
                        run.log(f"{who}: the {kind} cloth at ({xy[0]:.3f}, {xy[1]:.3f}) is tried again ({tried + 1})")
                        view.pinned = None
                        continue
                    if not ok and into == "half" and refused and pull_later and not dragging:
                        # out of reach where it lies (an outer cloth): the ones it can fold first, then this one pulled in
                        later.append(where.copy())
                        run.log(f"{who}: the cloth at ({where[0]:.3f}, {where[1]:.3f}) cannot be folded where it lies: "
                                f"after the others, dragged in first")
                        view.pinned = None
                        continue
                    if ok and into == "quarter" and getattr(cloth, "colour", None) in getattr(view, "known", ()):
                        finished.add(cloth.colour)
                    if ok and into == "quarter":
                        if kept:
                            # its outer cloth is still to be pulled in over this place: this quarter out of the
                            # way; it is brought back into the area at the end. FIRST the outer cloth a touch
                            # further away: the quarter passes right beside it on its way out and caught it
                            if not parked:
                                kept[:] = [nudge_outer(view, arm, k) for k in kept]
                            where = park_quarter(view, arm, where, len(quarters))
                            parked.append((where.copy(), cloth.colour if cloth.colour in finished else None))
                        else:
                            # the last one: it STAYS where it was folded, in the area (2026-11-26: it was moved
                            # out of the tape too, and the cloths ended outside the area)
                            with run.lock:
                                run.shared.setdefault("laid", []).append(np.asarray(where, float).copy())
                    made_badly = (not ok and into == "half" and not refused and not move_failed and not still_flat
                                  and any(" mm (" in str(text) for _, text in run.results[marks:]))
                    if made_badly:
                        # the fold was made but the look after it finds neither a half nor a flat cloth (crooked, a
                        # corner turned back): its second fold is tried all the same, where it lies
                        open_halves.append(where.copy())
                        sloppy.append(where.copy())
                        run.log(f"{who}: the fold at ({where[0]:.3f}, {where[1]:.3f}) came out badly: its second "
                                f"fold is tried all the same")
                        view.pinned = None
                        continue
                    (halves if ok and into == "half" else quarters if ok else skipped).append(where.copy())
                    if ok and into == "half":
                        open_halves.append(where.copy())
                    if kind == "half":                           # folded on (or given up): no longer an open half
                        open_halves[:] = [h for h in open_halves if np.linalg.norm(h - np.asarray(xy, float)) > 0.15]
                        sloppy[:] = [h for h in sloppy if np.linalg.norm(h - np.asarray(xy, float)) > 0.15]
                    if not ok:
                        run.log(f"{who}: left at ({where[0]:.3f}, {where[1]:.3f}), on with the next")
                    view.pinned = None
        if (s["fast_fold"].get("both") or {}).get("return", True):
            for xy, colour in parked:                        # the folds done: the parked quarters back into the area
                try:
                    return_quarter(view, arm, xy, colour)
                except RuntimeError as error:
                    run.log(f"{who}: its parked quarter was not brought back ({error})")
    except StopRequested:
        run.log(f"{who}: stopped (q)")
        raise
    result = {"half": len(halves), "quarter": len(quarters), "skipped": len(skipped)}
    run.results.append((who, f"{result['half']} folded in half, {result['quarter']} to a quarter, "
                             f"{result['skipped']} left"))
    return result


def run_both(run, first=True, second=None, pull=False, arms=ARMS):
    """Both arms at once, each with its own cloths (arm_worker in a thread of its own): neither waits for the other.
    q stops both."""
    import threading

    errors = {}

    stagger = float((run.s["fast_fold"].get("both") or {}).get("start_stagger", 0.0) or 0.0)

    def work(arm, wait=0.0):
        try:
            # the second arm starts a few seconds after the first (both.start_stagger): the folds are mirrored, so
            # both first folds put their corner down at the table's middle, ~10 cm apart; started together the two
            # grippers were there at the same moment. Once, at the start; nothing is checked or waited for later
            until = time.monotonic() + wait
            while time.monotonic() < until:
                run.check()
                time.sleep(0.05)
            arm_worker(run, arm, first, second, pull)
        except Exception as error:                   # noqa: BLE001  (StopRequested too: the other one stops by q)
            errors[arm] = error
            if type(error).__name__ != "StopRequested":
                import traceback

                run.log(traceback.format_exc())

    run.phase(f"both arms: each folds the cloths in front of it to a half, then to a quarter")
    pools = {}
    if (run.s["fast_fold"].get("both") or {}).get("plan_in_process", True):
        # one planning process per arm, started now (it loads the arm's model while the sweeps run)
        import concurrent.futures
        import multiprocessing

        try:
            import planning.ik

            warm = []
            for arm in arms:
                pools[arm] = concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
                warm.append(pools[arm].submit(_warm_job, arm, run.s, planning.ik.ALLOW_URDF_LIMITS))
            run.plan_pool = pools
            # everything loaded BEFORE the first move (the arms are at home): the planning processes with their
            # arm's model, and the camera's first look. Loading them while the arms swept made the start slow and
            # jerky (the arms' loops shared the computer with it)
            started = time.monotonic()
            limit = float((run.s["fast_fold"].get("both") or {}).get("warm_up", 12.0))
            for job in warm:
                while time.monotonic() - started < limit:
                    run.check()
                    try:
                        job.result(timeout=0.2)
                        break
                    except concurrent.futures.TimeoutError:
                        continue
                    except Exception as error:           # noqa: BLE001  (it plans in the thread instead, later)
                        run.log(f"(a planning process did not warm up: {error})")
                        break
            looker = getattr(getattr(run, "views", None), "looker", None)
            while looker is not None and looker.latest()[0] is None and time.monotonic() - started < limit:
                run.check()
                time.sleep(0.05)
            run.log(f"ready: the planners and the camera's first look, {time.monotonic() - started:.1f} s")
        except Exception as error:                       # noqa: BLE001
            if type(error).__name__ == "StopRequested":
                raise
            run.log(f"(no planning processes ({error}): planned in the arms' threads)")
            run.plan_pool = None
    threads = [threading.Thread(target=work, args=(arm, n * stagger), name=f"fast-{arm}")
               for n, arm in enumerate(a for a in arms if a in run.robots)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        run.plan_pool = None
        for pool in pools.values():
            pool.shutdown(wait=False, cancel_futures=True)
    run.phase("done")
    stop = next((e for e in errors.values() if type(e).__name__ == "StopRequested"), None)
    if stop is not None:
        raise stop
    return not errors


# ---------------------------------------------------------------------------------------------- the commands
def plan_only(args, s, log=print):
    """The plan's numbers for a cloth lying where the pull leaves it (or --x --y --yaw: its centre, TABLE m, deg):
    no arm, no camera."""
    import copy

    import planning.ik
    from games.cloth_folding.fold_half import ArmIK

    planning.ik.ALLOW_URDF_LIMITS = True                 # a computer without the arms' calibration
    s = copy.deepcopy(s)
    s["fold_half"]["ik_cache"] = False
    arm = args.arm or s["fast_fold"].get("arm") or ARMS[0]       # "both": each arm its own cloths (run_both)
    pose = target_pose(s, arm)
    if getattr(args, "x", None) is not None and getattr(args, "y", None) is not None:
        pose.centre = np.array([float(args.x), float(args.y)])
    pose.angle = math.radians(float(getattr(args, "yaw", None) or 0.0))
    log(f"fast fold, the plan only: {arm}, the cloth's centre at ({pose.centre[0]:.3f}, {pose.centre[1]:.3f}) m, "
        f"turned {math.degrees(pose.angle):.0f} deg")
    ik = ArmIK(arm, s)
    try:
        plan = plan_fold(ik, pose.corners(), arm, s, log)
        if not getattr(args, "half_only", False) and (s["fast_fold"].get("quarter") or {}).get("enabled", True):
            half = half_after(plan.corners)
            log("the second fold, the half where the first fold leaves it:")
            try:
                plan_quarter(ik, half, arm, s, log)
            except RuntimeError as error:
                there = half_target_pose(s, arm)
                log(f"  cannot plan it there ({error})")
                log(f"the second fold, the half brought closer first, its centre at ({there.centre[0]:.3f}, "
                    f"{there.centre[1]:.3f}) m:")
                plan_quarter(ik, there.corners(), arm, s, log)
    except RuntimeError as error:
        log(f"  cannot plan the fold ({error})")
        return False
    finally:
        ik.close()
    return True


def _wait_enter(run, prompt):
    """Wait for Enter in the terminal (True) or q / x typed there, or q in the camera window (False)."""
    import select
    import sys

    from games.cloth_folding import tune_gui

    try:                                                 # "fold again" pressed during the fold does not count
        tune_gui.AGAIN.unlink()                          # ("stop" does: the loop ends after the fold)
    except OSError:
        pass
    run.log(prompt)
    while not run.stop.is_set():
        asked = tune_gui.take_flag()                     # the tuning window's buttons (calibrate_grip.py)
        if asked:
            run.log(f"  (the tuning window: {'fold again' if asked == 'again' else 'stop'})")
            return asked == "again"
        ready, _, _ = select.select([sys.stdin], [], [], 0.2)
        if ready:
            text = sys.stdin.readline().strip().lower()
            return text not in ("q", "x", "quit", "exit")
    return False


def reload_settings(s, duration=None):
    """The config read again into s (in place: the run keeps the same dict), so a change to cloth_folding.yaml takes
    effect on the next fold of a --loop; --duration kept over it."""
    from perception.cloth import settings as cloth_settings

    fresh = cloth_settings.load()
    for key in list(s):
        if key not in fresh:
            del s[key]
    s.update(fresh)
    if duration:
        s["fast_fold"]["duration"] = float(duration)


def run_loop(run, arm, pull=None, duration=None, first=True, second=None, once=None):
    """The folds again and again (run_folds): after each the arm is home, the cloth is laid out again by hand, Enter
    folds it again (the config read again first: tune cloth_folding.yaml between folds); q + Enter or q in the
    camera window stops."""
    n = 0
    while True:
        n += 1
        run.log(f"===== fast fold {n} =====")
        before = len(run.results)
        try:
            if once is not None:                          # both arms (run_both)
                once(run)
            else:
                run_folds(run, arm, pull, first, second)
        except RuntimeError as error:                    # one fold failing does not end the loop
            run.log(f"  fast fold {n}: {error}")
        for step, result in run.results[before:]:
            run.log(f"  fast fold {n}: {step}: {result}")
        if not _wait_enter(run, f"fast fold {n} done: lay the cloth out again, then Enter (or the tuning window's "
                                f"'Save + fold again') to fold again (q + Enter: stop; cloth_folding.yaml is "
                                f"read again)"):
            return
        try:
            reload_settings(run.s, duration)
        except Exception as error:                       # a typo in the YAML: keep the old settings, say so
            run.log(f"  cloth_folding.yaml not read again ({error}): the last settings kept")
        run.follow(None)
        run.seen = None


def main(args, s, log=print):
    """The real arms and the ZED (python run_game.py cloth_folding fast-fold)."""
    if getattr(args, "duration", None):
        s["fast_fold"]["duration"] = float(args.duration)
    if getattr(args, "plan_only", False):
        return plan_only(args, s, log)
    from games.cloth_folding.workflow import execute
    from hardware.arm import connect_robot, park_and_disconnect
    from perception.cloth.camera import Zed

    arm = args.arm or s["fast_fold"].get("arm") or ARMS[0]       # "both": each arm its own cloths (run_both)
    # --pull: drag into place first; --no-pull: fold where it lies (the default now: fast_fold.pull_first false)
    pull = True if getattr(args, "pull", False) else False if getattr(args, "no_pull", False) else None
    zed = Zed(args)
    robots = {}
    try:
        for a in ARMS:                                   # both: the camera leaves both out of the picture
            try:
                robots[a] = connect_robot(a)
            except ConnectionError as error:             # a motor that does not answer: say which arm's
                raise SystemExit(f"{a} did not connect: {error}\n  Its motor bus did not answer: nothing of the fast "
                                 f"fold ran. Check that no other program has the arms open (teleop, an earlier run), "
                                 f"the arm's power supply, and the cable to the motor named above (the gripper's is "
                                 f"the last in the chain); then run it again.") from error
        first = not getattr(args, "quarter_only", False)       # --quarter-only: the cloth is already folded in half
        second = False if getattr(args, "half_only", False) else None    # --half-only; None: fast_fold.quarter.enabled
        if arm == "both":
            once = lambda run: run_both(run, first, second, bool(pull))       # noqa: E731
            steps = (lambda run: run_loop(run, arm, pull, getattr(args, "duration", None), first, second, once=once)) \
                if getattr(args, "loop", False) else once
        else:
            steps = (lambda run: run_loop(run, arm, pull, getattr(args, "duration", None), first, second)) \
                if getattr(args, "loop", False) else (lambda run: run_folds(run, arm, pull, first, second))
        # no 3D (PyBullet) window: it ran in this process, and drawing a planned path in it (hundreds of lines) held
        # the arms' threads up for ~30 s before each move
        return execute(robots, zed, s, log, title="cloth folding: fast fold", tape_every=1e9, steps=steps, sim=False)
    finally:
        zed.close()
        for robot in robots.values():                    # the run over (done, stopped, Ctrl+C): the arms go limp
            if hasattr(getattr(robot, "config", None), "disable_torque_on_disconnect"):
                robot.config.disable_torque_on_disconnect = True
            park_and_disconnect(robot, park=False, release=True)
