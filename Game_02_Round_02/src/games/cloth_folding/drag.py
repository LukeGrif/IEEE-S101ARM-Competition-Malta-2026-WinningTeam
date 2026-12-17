"""Moving a cloth by pressing one fingertip on it and dragging: where to press and which way to drag so the cloth
ends where it is wanted (the "drag" steps of workflow.py: into the folding zone, the half-folded cloth turned a
quarter turn, the folded cloth to its place).

    pose = pose_from_corners(cloth.corners_table)            # centre, long side's angle, size (TABLE, m)
    plan = plan_drag(pose, target, s)                        # DragPlan: arm, contact point, finger path, predicted pose
    plans = plan_drags(pose, target, s)                      # up to drag.max_drags drags, each from the last's result

The model (tow): the cloth is a flat sheet lying on the table with even friction; the pressed fingertip holds one
point of it; dragging the finger, the sheet moves the least it can (quasi-static: the rotation about the held point
that needs the least sliding against the table, found every drag.step). Pulled, a sheet trails behind its held
point and turns towards the pull; that is how a drag along an arc turns it. A push is not used: a real cloth
buckles under it (the finger must pull: it starts moving away from the cloth's middle).

The search: contact points over the cloth (inset drag.inset from its edges: the corners, the edge middles, the
middle), every way the cloth can lie the same (a square: 4 quarter turns; a rectangle: 2), finger paths that are
bows (near circular arcs) from the contact point to where that point lies in the target pose (drag.bulges: the arc's sagitta
as a share of its chord, both ways), each arm. Each candidate is towed; the best is the one ending nearest the
target (centre error + drag.turn_weight x angle error) whose whole path the arm reaches (drag.reach, finger near the
table) away from the other arm's base. All candidates are towed at once (numpy over candidates).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from core import arms as arm_config

ARMS = ("follower_pink", "follower_blue")


@dataclass
class Pose:
    centre: np.ndarray          # (x, y) TABLE [m]
    angle: float                # the long side's direction [rad] (mod pi; a square: mod pi / 2)
    size: tuple                 # (long, short) [m]

    @property
    def square(self):
        return abs(self.size[0] - self.size[1]) < 0.25 * self.size[0]

    def corners(self):
        c, s_ = math.cos(self.angle), math.sin(self.angle)
        a, b = self.size[0] / 2, self.size[1] / 2
        u, v = np.array([c, s_]), np.array([-s_, c])
        return np.array([self.centre + i * a * u + j * b * v for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])

    def to_world(self, local):
        c, s_ = math.cos(self.angle), math.sin(self.angle)
        R = np.array([[c, -s_], [s_, c]])
        return np.asarray(local, float) @ R.T + self.centre

    def to_local(self, world):
        c, s_ = math.cos(self.angle), math.sin(self.angle)
        R = np.array([[c, -s_], [s_, c]])
        return (np.asarray(world, float) - self.centre) @ R


def pose_from_corners(corners):
    """A Pose from four corners in order round the cloth (TABLE xy)."""
    c = np.asarray(corners, float)[:, :2]
    sides = [c[(k + 1) % 4] - c[k] for k in range(4)]
    lengths = [np.linalg.norm(v) for v in sides]
    a = (lengths[0] + lengths[2]) / 2
    b = (lengths[1] + lengths[3]) / 2
    long_side = sides[0] if a >= b else sides[1]
    angle = math.atan2(long_side[1], long_side[0]) % math.pi
    return Pose(c.mean(axis=0), angle, (max(a, b), min(a, b)))


def angle_error(pose, target):
    """The smallest turn [rad] from pose to target (mod the cloth's symmetry)."""
    period = math.pi / 2 if pose.square else math.pi
    return abs((target.angle - pose.angle + period / 2) % period - period / 2)


def pose_error(pose, target, s):
    d = s["drag"]
    return float(np.linalg.norm(pose.centre - target.centre)) + float(d["turn_weight"]) * angle_error(pose, target)


def target_pose(name, size, s):
    """The pose a step wants (TABLE): "zone" (the flat cloth in the folding zone: centred between the arms, its
    near edge at zone.near_x, edges along the tape), "turned" (the half-folded cloth turned so its long side
    points away from the arms, its near edge at zone.turned_near_x: nearer the arms, so the second fold's far
    corners are within reach), "place" (the folded cloth at place.centre)."""
    z = s["zone"]
    near = float(z["near_x"])
    long, short = size
    if name == "zone":
        return Pose(np.array([near + short / 2, float(z["y"])]), 0.0, size)
    if name == "turned":
        return Pose(np.array([float(z.get("turned_near_x", near)) + long / 2, float(z["y"])]), 0.0, size)
    if name == "place":
        p = s["place"]
        return Pose(np.array([float(v) for v in p["centre"]]), math.radians(float(p["angle_deg"])), size)
    raise ValueError(name)


# ---------------------------------------------------------------------------------------------- the tow model
def sample_points(pose, n=8):
    """n x n points over the cloth (TABLE xy), its friction spread evenly."""
    u = (np.arange(n) + 0.5) / n - 0.5
    gu, gv = np.meshgrid(u * pose.size[0], u * pose.size[1], indexing="ij")
    return pose.to_world(np.column_stack([gu.ravel(), gv.ravel()]))


def tow(points, paths, iterations=22):
    """Tow sheets: points (C x m x 2), paths (C x K x 2: the held point's positions, the first where it is held).
    Each step the sheet turns about the held point by the turn that needs the least sliding (the sum of the
    points' speeds: convex in the turn, found by bisection on its slope) and moves with it. Returns the points at
    the end (C x m x 2) and each sheet's total turn [rad] (C)."""
    pts = np.array(points, float)
    paths = np.asarray(paths, float)
    C, K = paths.shape[:2]
    total = np.zeros(C)
    for k in range(K - 1):
        pin, d = paths[:, k], paths[:, k + 1] - paths[:, k]
        r = pts - pin[:, None, :]
        perp = np.stack([-r[..., 1], r[..., 0]], axis=-1)                     # z x r
        reach = np.linalg.norm(r, axis=2).max(axis=1)
        hi = np.linalg.norm(d, axis=1) / np.maximum(0.2 * reach, 1e-6)        # no turn moves points this fast
        lo = -hi
        for _ in range(iterations):
            w = (lo + hi) / 2
            v = d[:, None, :] + w[:, None, None] * perp
            slope = np.sum(np.sum(v * perp, axis=2) / np.maximum(np.linalg.norm(v, axis=2), 1e-12), axis=1)
            hi = np.where(slope > 0, w, hi)
            lo = np.where(slope > 0, lo, w)
        w = (lo + hi) / 2
        c, s_ = np.cos(w), np.sin(w)
        rot = np.stack([np.stack([c, -s_], -1), np.stack([s_, c], -1)], -2)  # C x 2 x 2
        pts = paths[:, k + 1][:, None, :] + np.einsum("cij,cmj->cmi", rot, r)
        total += w
    return pts, total


def arc(a, b, bulge, n):
    """n points of a bow from a to b: the chord bent sideways by bulge x its length at the middle (+: to the left
    of a -> b), a parabola (near enough a circular arc for these bends)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    chord = b - a
    length = np.linalg.norm(chord)
    t = np.linspace(0.0, 1.0, n)
    pts = a + chord * t[:, None]
    if length > 1e-9 and abs(bulge) > 1e-9:
        left = np.array([-chord[1], chord[0]]) / length
        pts += left * (4.0 * bulge * length * t * (1.0 - t))[:, None]
    return pts


# ---------------------------------------------------------------------------------------------- the search
@dataclass
class DragPlan:
    arm: str
    contact: np.ndarray          # where the fingertip presses (TABLE xy)
    path: np.ndarray             # the fingertip's path over the table (n x 2), from the contact point
    start: Pose
    predicted: Pose              # where the tow model says the cloth ends
    error: float                 # pose_error(predicted, target)


def reachable(arm, points, s):
    """Whether the fingertip can be at every point (n x 2) with the finger near the table: within drag.reach of the
    arm's base, beyond the other arm's base by drag.keep_out, on the table."""
    d = s["drag"]
    lo, hi = (float(v) for v in d["reach"])
    base = np.array([arm_config.base(arm)["x"], arm_config.base(arm)["y"]])
    r = np.linalg.norm(points - base, axis=-1)
    ok = (r >= lo) & (r <= hi) & (points[..., 0] >= float(d["min_x"]))
    for other in ARMS:
        if other != arm:
            ob = np.array([arm_config.base(other)["x"], arm_config.base(other)["y"]])
            ok &= np.linalg.norm(points - ob, axis=-1) >= float(d["keep_out"])
    return ok.all(axis=-1)


def candidates(pose, target, s, extra=None):
    """[(contact local (u, v), the target pose of that symmetry, the contact's end point)]. extra: TABLE xy of one
    more press point to try (a plan B step's press: the grid's points are drag.inset from the edges, too near a
    corner the arm reaches only further in)."""
    d = s["drag"]
    inset = float(d["inset"])
    a, b = pose.size[0] / 2 - inset, pose.size[1] / 2 - inset
    locals_ = [(i * a, j * b) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    if extra is not None:
        locals_.append(tuple(pose.to_local(np.asarray(extra, float))))
    turns = 4 if pose.square else 2
    out = []
    for k in range(turns):
        # the cloth's frame turned by k x (2 pi / turns) lies the same: try each as "this side goes there"
        t = Pose(target.centre, target.angle + k * 2 * math.pi / turns, target.size)
        for loc in locals_:
            out.append((np.array(loc), t, t.to_world(loc)))
    return out


def plan_drag(pose, target, s, arms=ARMS, exclude=(), press_near=None, press_radius=0.07, press_strict=False,
              press_closest=False, press_max=0.10):
    """The best single drag from pose towards target, or None when no candidate is reachable and pulling.
    press_near: TABLE xy: only press points within press_radius of it (a corner chosen by teleop), when any is
    reachable there (press_strict: else no drag at all, never one pressed elsewhere; press_closest: the reachable
    press points nearest it, within 3 cm of the nearest, however far that is)."""
    d = s["drag"]
    step = float(d["step"])
    cands = candidates(pose, target, s, extra=press_near)
    rows = []                                   # (arm, contact world, path)
    centre = pose.centre
    for loc, t, end in cands:
        start = pose.to_world(loc)
        chord = end - start
        if np.linalg.norm(chord) < 0.01:
            continue
        for bulge in d["bulges"]:
            path = arc(start, end, float(bulge), max(3, int(math.ceil(np.linalg.norm(chord) * (1 + abs(bulge)) / step)) + 1))
            first = path[min(2, len(path) - 1)] - path[0]
            out = start - centre
            mp = float(d["min_pull"])
            if np.linalg.norm(out) > 0.02 and (
                    float(first @ out) < mp * np.linalg.norm(first) * np.linalg.norm(out)
                    or (mp > 0 and float(chord @ out) < mp * np.linalg.norm(chord) * np.linalg.norm(out))):
                continue                         # it would push the cloth (pressed on the side it moves away from,
                #                                  at the start or overall): a real one crumples. Pulled: the press
                #                                  point on the side it moves towards (drag.min_pull)
            for arm in arms:
                if (arm, round(float(start[0]), 3), round(float(start[1]), 3)) in exclude:
                    continue
                if reachable(arm, path, s):
                    rows.append((arm, start, path))
    if press_near is not None:
        near = [r for r in rows if float(np.linalg.norm(r[1] - np.asarray(press_near, float))) <= press_radius]
        if press_closest and rows:
            dist = [float(np.linalg.norm(r[1] - np.asarray(press_near, float))) for r in rows]
            # the nearest reachable ones, but never farther than press_max from the asked spot (it wandered to the
            # cloth's other corner, 22 cm away, on 2026-11-23)
            rows = [r for r, di in zip(rows, dist) if di <= min(min(dist) + 0.03, press_max)]
        else:
            rows = near if (near or press_strict) else rows    # none reachable there: the planner's own choice
    if not rows:
        return None
    K = max(len(p) for _, _, p in rows)
    paths = np.stack([np.vstack([p, np.repeat(p[-1:], K - len(p), axis=0)]) for _, _, p in rows])
    pts0 = sample_points(pose)
    ends, turns = tow(np.repeat(pts0[None], len(rows), axis=0), paths)
    best = None
    for i, (arm, start, path) in enumerate(rows):
        centre_end = ends[i].mean(axis=0)
        predicted = Pose(centre_end, pose.angle + turns[i], pose.size)
        err = pose_error(predicted, target, s) + float(d["length_weight"]) * float(
            np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        if best is None or err < best.error:
            best = DragPlan(arm, start, path, pose, predicted, err)
    best.error = pose_error(best.predicted, target, s)
    return best


def deeper(plan, pose, misses, s):
    """The same drag again after it missed the cloth (it hardly moved): the press point drag.miss_step further into
    the cloth per miss in a row (towards its centre, never past it), the finger path the same shape and length from
    there, so the cloth is towed as planned. None when that arm cannot reach the shifted path."""
    d = s["drag"]
    toward = np.asarray(pose.centre, float) - np.asarray(plan.contact, float)
    dist = float(np.linalg.norm(toward))
    go = min(float(d["miss_step"]) * misses, dist)
    contact = np.asarray(plan.contact, float) + (toward / dist * go if dist > 1e-6 else 0.0)
    path = np.asarray(plan.path, float) + (contact - np.asarray(plan.path[0], float))
    if not reachable(plan.arm, path, s):
        return None
    return DragPlan(plan.arm, contact, path, pose, plan.predicted, plan.error)


def plan_drags(pose, target, s, arms=ARMS):
    """Drags one after another (each from the tow model's result of the last) until the cloth is within
    drag.tolerance of the target or drag.max_drags; [DragPlan] (empty when it is there already)."""
    d = s["drag"]
    plans = []
    current = pose
    for _ in range(int(d["max_drags"] or 0) or 10):      # 0 (no limit in the round): plan 10 ahead at most
        if close_enough(current, target, s):
            break
        plan = plan_drag(current, target, s, arms)
        if plan is None or (plans and plan.error >= pose_error(current, target, s) - 0.002):
            break
        plans.append(plan)
        current = plan.predicted
    return plans


def close_enough(pose, target, s):
    d = s["drag"]
    return (float(np.linalg.norm(pose.centre - target.centre)) <= float(d["tolerance_m"])
            and math.degrees(angle_error(pose, target)) <= float(d["tolerance_deg"]))
