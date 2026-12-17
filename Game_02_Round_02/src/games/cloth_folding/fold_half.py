"""Folding one cloth in half once, with both arms: the first movement strategy (no fail-safes yet).

    python run_game.py cloth_folding fold-half                  # THE REAL ARMS + the ZED, with a live window
    python run_game.py cloth_folding fold-half --plan-only outputs/cloth_frames/<frame>.npz [--view]
                                                                # a saved frame / picture: the plan only, no arm

The cloth is assumed to lie reasonably: about square to the arms, its near edge about 2-7 cm out from their bases
(a 300 mm cloth's far corners are then 33-38 cm out and the jaws, along the side edge, reach ~3 cm past
them: near the arms' reach). The steps:

  1. look        the perception (perception.py) gives the cloth's four corners (TABLE frame). The two nearest the
                 arms' bases are the ones picked up; each arm takes the one on its side. Each one's target is the
                 corner across the cloth from it on the same side (along the edge leading away from the arms):
                 bringing the near edge onto the far edge folds the cloth in half.
  2. grasp       top-down, the jaws closing along the side edge the corner travels (from the corner towards its
                 target), the fixed (non-actuated) finger on the corner (fold_half.corner_offset) and the open
                 moving jaw over the cloth along that edge: closing, it pulls the cloth in to the fixed finger
                 (fold_half.flip_jaws: the real fixed finger is on the other side from the URDF's). Each arm comes
                 down over its spot, then lowers the fingers onto the table in small steps watching its motors' current: when the current rises (the fingers on the table) it
                 presses fold_half.press_depth further and stops (at most fold_half.press_max below the expected
                 table contact). Then both grippers close at the same time (current feedback, hardware/gripper.py).
  3. carry       each held corner along a low smooth arch to its target: straight over the table in plan, its height
                 a skewed bell (fold_half.arch_height, peak at fold_half.arch_peak of the way, width arch_width). The
                 jaws stay along the edge. The gripper stays as near straight down as the arm reaches: far out it
                 tilts (in the arm's plane, up to fold_half.max_tilt_deg), the far corners need about 30-60 deg.
  4. recheck     both arms stop at the arch's peak; the camera looks again (the cloth may have moved; the arms left
                 out of the picture at their peak poses, arms.py): each target is
                 the detected corner nearest the old one (kept when not seen), and the second half of the arch is
                 planned again to it.
  5. place       down the rest of the arch to just over the target, then pressed onto the table the same way as at
                 the grasp; both grippers open; both arms lift (fold_half.lift) and go home.

The IK (ArmIK) is a small Levenberg-Marquardt solve of its own over the 5 joints, on Game 1's planning world
(planning/sim.py World: the joint limits from the motor calibration): the TCP's position, the gripper's direction
(straight down, or tilted by the least that reaches) and the jaws' direction are all goals at once, so the wrist roll
needs no search. Each pose starts from the one before (smooth paths), else from a few typical postures. The arches
are joint paths through IK poses every fold_half.step along the curve (no RRT: the shape of the path is the point;
no collision check: the fingers are meant to touch the table). The whole fold is planned before anything moves; the
second half is planned again at the peak. The arms move with hardware/arm.py.
"""
from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from core import arms as arm_config
from core.arms import arm_from_table

ARMS = ("follower_pink", "follower_blue")


# ---------------------------------------------------------------------------------------------- geometry
@dataclass
class Grip:
    """One arm's part: the corner it takes and where that corner goes (TABLE frame, m), and the jaws' direction."""
    arm: str
    corner: np.ndarray           # the near corner (x, y)
    target: np.ndarray           # the far corner it is brought onto
    along: np.ndarray            # unit vector along the side edge, from this corner towards its target: the jaws
                                 # close along it, the fixed finger on the corner's side (pointing -along)


def choose_corners(corners_table):
    """{arm: Grip} from the cloth's four corners (4 x 2, TABLE, in order round the cloth): the two nearest the arms'
    bases are taken (each by the arm on its side: pink has y > 0); each one's target is its other neighbour."""
    c = np.asarray(corners_table, float)
    bases = {a: np.array([arm_config.base(a)["x"], arm_config.base(a)["y"]]) for a in ARMS}
    near_score = [min(np.linalg.norm(p - b) for b in bases.values()) for p in c]
    i, j = np.argsort(near_score)[:2]
    if (j - i) % 4 not in (1, 3):                    # not neighbours (a diamond): the two with the smallest x
        i, j = np.argsort(c[:, 0])[:2]
    grips = {}
    for k, other in ((i, j), (j, i)):
        neighbours = [(k - 1) % 4, (k + 1) % 4]
        far = next(n for n in neighbours if n != other)
        along = (c[far] - c[k]) / np.linalg.norm(c[far] - c[k])
        arm = "follower_pink" if c[k][1] > c[other][1] else "follower_blue"
        grips[arm] = Grip(arm, c[k].copy(), c[far].copy(), along)
    return grips


def grasp_xy(corner, along, s):
    """The grasp point (TCP, TABLE xy) that puts the fixed finger's middle on the corner (corner_offset outside it), the
    jaws along the side edge `along` (from the corner towards its target: the moving jaw over the cloth)."""
    from hardware.gripper import FINGER_THICK, FIXED_FACE

    f = s["fold_half"]
    return np.asarray(corner, float) + along * (FIXED_FACE + FINGER_THICK / 2 - float(f["corner_offset"]))


def bell(t, peak, width):
    """A skewed bell on [0, 1]: 0 at both ends, 1 at t = peak (t^a (1-t)^b, a / (a + b) = peak)."""
    a, b = width * peak, width * (1.0 - peak)
    t = np.clip(np.asarray(t, float), 0.0, 1.0)
    return (t ** a) * ((1.0 - t) ** b) / ((peak ** a) * ((1.0 - peak) ** b))


def arch(start, end, height, peak, width, step, part=(0.0, 1.0)):
    """Points (n x 3, TABLE m) of the low arch from start to end (xyz): straight in plan, the height start -> end
    plus height x bell; part: the stretch of it (e.g. (0, peak) up to the peak, (peak, 1) from it on)."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    length = np.linalg.norm(end[:2] - start[:2]) + height
    n = max(2, int(math.ceil(length * (part[1] - part[0]) / step)) + 1)
    t = np.linspace(part[0], part[1], n)
    pts = start[None, :] + (end - start)[None, :] * t[:, None]
    pts[:, 2] += height * bell(t, peak, width)
    return pts


def second_half(peak_point, end, height_above_end, peak, width, step):
    """From the peak (where the arm stopped) down to a new end: the bell's falling half, re-scaled to start at the
    peak's height."""
    peak_point, end = np.asarray(peak_point, float), np.asarray(end, float)
    n = max(2, int(math.ceil((np.linalg.norm(end[:2] - peak_point[:2]) + height_above_end) / step)) + 1)
    u = np.linspace(0.0, 1.0, n)
    t = peak + u * (1.0 - peak)
    pts = peak_point[None, :] + (end - peak_point)[None, :] * u[:, None]
    pts[:, 2] = end[2] + (peak_point[2] - end[2]) * bell(t, peak, width)
    return pts


# ---------------------------------------------------------------------------------------------- IK
LEVER = 0.05                     # [m per rad]: how a direction error weighs against a position error in the IK
POSTURES = ((0.08, 0.48, 1.0), (-0.5, 0.9, 1.2), (0.6, 0.0, 1.0), (-1.0, 1.4, 1.2))   # lift, elbow, wrist flex
                                 # [rad]: starts for the IK, about top-down from near the base to far out


PYBULLET_LOCK = threading.RLock()   # both arms' threads (the folds, the sweeps) call PyBullet: one at a time
#                                     (calls from two threads at once crashed it; heavy planning goes to processes)


class ArmIK:
    """Top-down poses for one arm: Game 1's planning world (planning/sim.py) with the table allowed under the
    fingers, the wrist roll set so the fixed finger points a given way over the table."""

    def __init__(self, arm, s):
        import planning.ik  # noqa: F401
        from hardware.arm import HOME_Q
        from planning.sim import World

        self.arm, self.s = arm, s
        self.world = World([], list(HOME_Q), gui=False, clearance=-0.03, arm=arm,
                           calibration_path=arm_config.follower_calibration(arm))
        self.to_arm = arm_from_table(arm)
        self.to_table = np.linalg.inv(self.to_arm)
        # which side of the grasp frame the real fixed finger is on: the URDF's +x, or (flip_jaws) the other one
        self.side = -1.0 if s["fold_half"].get("flip_jaws", False) else 1.0
        # this arm's own lock for its own PyBullet world: one thread at a time in it, but the two arms' threads do
        # not wait for each other (one shared lock made an arm's touch wait while the other arm planned for seconds)
        self.lock = threading.RLock()
        self._cache_load()
        import atexit

        atexit.register(self.cache_save)         # the poses worked out this run kept for the next (also after q)

    # ------------------------------------------------------------------ remembered poses (fold_half.ik_cache)
    # Every pose worked out is remembered, on disk too (outputs/cloth_folding/ik_cache_<arm>.pkl): the layout is the
    # same every round, so the same moves need no working out again. A point no seed reaches is remembered as such
    # (that search is the slow one: ~25 starts x ~13 tilts). The file is for this calibration only (its key).
    def _cache_key_base(self):
        import hashlib

        f = self.s["fold_half"]
        parts = ["v3",                           # the solver's version: older files (other answers) not used
                 np.round(self.to_arm, 6).tobytes(), str(f.get("max_tilt_deg")), str(f.get("roll_limit_deg")),
                 str(f.get("flip_jaws")), str(arm_config.follower_calibration(self.arm))]
        try:
            parts.append(str(Path(arm_config.follower_calibration(self.arm)).stat().st_mtime_ns))
        except Exception:                        # noqa: BLE001
            pass
        return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]

    def _cache_path(self):
        from core.paths import OUTPUTS

        return OUTPUTS / "cloth_folding" / f"ik_cache_{self.arm}.pkl"

    def _cache_load(self):
        import pickle

        self._cache, self._fails, self._new = {}, set(), 0
        self._cache_on = bool(self.s["fold_half"].get("ik_cache", True))
        self._cache_id = self._cache_key_base() if self._cache_on else ""
        if not self._cache_on:
            return
        try:
            with open(self._cache_path(), "rb") as fh:
                data = pickle.load(fh)
            if data.get("id") == self._cache_id:
                self._cache, self._fails = data.get("poses", {}), set(data.get("fails", ()))
        except Exception:                        # noqa: BLE001 (none yet, or another calibration's)
            pass
        self._near = [(np.array(k[0], float) / 1000.0, np.array(k[1], float) / 50.0, np.array(q, float))
                      for k, q in self._cache.items() if k[-1] == "q"]
        self._near_arr = None

    def _remember(self, key, q):
        self._cache[key] = tuple(float(v) for v in q)
        if key[-1] != "q":
            return                               # only drag poses are starts for other drags
        self._near.append((np.array(key[0], float) / 1000.0, np.array(key[1], float) / 50.0, np.asarray(q, float)))
        self._near_arr = None

    def merge(self, poses):
        """Poses worked out elsewhere (a planning process: the usual folds, drags, parks) added to the remembered
        ones: the live plans start from them."""
        added = 0
        for k, q in poses.items():
            if k not in self._cache:
                self._remember(k, q)
                added += 1
        self._new += added
        return added

    def nearest(self, goal, outward, within=0.03):
        """The remembered pose nearest this TCP point (within `within` [m], the fixed finger the same way): a start
        for the solver that is next to the answer, so it converges at once. None if none is near."""
        if not self._near:
            return None
        if self._near_arr is None:
            self._near_arr = (np.array([g for g, _, _ in self._near]), np.array([o for _, o, _ in self._near]))
        goals, outs = self._near_arr
        d = np.linalg.norm(goals - np.asarray(goal, float)[None, :], axis=1)
        d[(outs @ np.asarray(outward, float)[:2]) < 0.9] = np.inf
        i = int(np.argmin(d))
        return self._near[i][2] if d[i] <= within else None

    def cache_save(self):
        import pickle

        if not self._cache_on or not self._new:
            return
        try:
            path = self._cache_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump({"id": self._cache_id, "poses": self._cache, "fails": self._fails}, fh)
            tmp.replace(path)
            self._new = 0
        except Exception:                        # noqa: BLE001 (only a speed-up)
            pass

    @staticmethod
    def _key(goal, outward, seed=None):
        k = (tuple(np.round(np.asarray(goal, float) * 1000.0).astype(int)),
             tuple(np.round(np.asarray(outward, float)[:2] * 50.0).astype(int)))
        if seed is not None:                     # the branch the path is on (the wrist roll, the elbow)
            k += (tuple(np.round(np.asarray(seed, float) / 0.25).astype(int)),)
        return k

    def arm_xyz(self, table_xyz):
        p = np.asarray(table_xyz, float)
        return (self.to_arm @ np.array([p[0], p[1], p[2], 1.0]))[:3]

    def frame(self, q):
        """(TCP TABLE xyz, its 3 x 3 rotation in TABLE): column 0 across the jaws towards the fixed finger, column 2
        out of the jaws (straight down for a top-down grip)."""
        with self.lock:
            return self._frame(q)

    def _frame(self, q):
        import pybullet as pb

        w = self.world
        w.checker._set_joint_state(q)
        state = pb.getLinkState(w.robot, w.checker.ee_link_index, computeForwardKinematics=True,
                                physicsClientId=w.client)
        R = np.array(pb.getMatrixFromQuaternion(state[5])).reshape(3, 3)
        return (self.to_table @ np.append(state[4], 1.0))[:3], self.to_table[:3, :3] @ R

    def fk(self, q):
        """(TCP TABLE xyz, the fixed finger's direction over the table: unit xy, TABLE)."""
        p, R = self.frame(q)
        towards_fixed = self.side * R[:2, 0]
        return p, towards_fixed / max(np.linalg.norm(towards_fixed), 1e-9)

    def _residual(self, q, goal, approach, outward):
        """What is left to do [m; rad x LEVER]: the TCP's offset, the gripper's direction's, the jaws' turn."""
        p, R = self.frame(q)
        fixed = self.side * R[:2, 0] / max(np.linalg.norm(R[:2, 0]), 1e-9)
        turn = math.atan2(fixed[0] * outward[1] - fixed[1] * outward[0], float(fixed @ outward))
        return np.concatenate([p - goal, LEVER * (R[:, 2] - approach), [LEVER * turn]])

    def _residual_jacobian(self, q, goal, approach, outward):
        """(_residual(q), its 7 x 5 Jacobian), from ONE pose of the model: each joint's axis and place give what a
        small turn of it does to the TCP's place and to the gripper's directions (a x (p - o), a x direction).
        _newton's own way (fold_half.fast_ik false) moves each joint a little and looks again: six poses a step."""
        import pybullet as pb

        w = self.world
        c = w.checker
        if getattr(self, "_joint_axes", None) is None:       # each joint's axis in its own link's frame (URDF)
            self._joint_axes = [np.array(pb.getJointInfo(w.robot, j, physicsClientId=w.client)[13], float)
                                for j in c.joint_indices]
        with self.lock:
            c._set_joint_state(q)
            ee = pb.getLinkState(w.robot, c.ee_link_index, computeForwardKinematics=True, physicsClientId=w.client)
            links = [pb.getLinkState(w.robot, j, computeForwardKinematics=True, physicsClientId=w.client)
                     for j in c.joint_indices]
        T = self.to_table
        p = (T @ np.append(ee[4], 1.0))[:3]
        R = T[:3, :3] @ np.array(pb.getMatrixFromQuaternion(ee[5])).reshape(3, 3)
        x, z = R[:, 0], R[:, 2]
        n2 = max(float(x[0] * x[0] + x[1] * x[1]), 1e-18)
        fixed = self.side * x[:2] / math.sqrt(n2)
        turn = math.atan2(fixed[0] * outward[1] - fixed[1] * outward[0], float(fixed @ outward))
        r = np.concatenate([p - goal, LEVER * (z - approach), [LEVER * turn]])
        J = np.empty((7, len(links)))
        for k, link in enumerate(links):
            o = (T @ np.append(link[4], 1.0))[:3]
            axis = T[:3, :3] @ (np.array(pb.getMatrixFromQuaternion(link[5])).reshape(3, 3) @ self._joint_axes[k])
            dx = np.cross(axis, x)
            J[:3, k] = np.cross(axis, p - o)
            J[3:6, k] = LEVER * np.cross(axis, z)
            J[6, k] = -LEVER * (x[0] * dx[1] - x[1] * dx[0]) / n2      # the jaws' turn: minus the fixed finger's
        return r, J

    def _newton(self, goal, approach, outward, q):
        """Levenberg-Marquardt over the 5 joints from q, within the joint limits. q or None."""
        w = self.world
        low, high = np.asarray(w._base_lower, float).copy(), np.asarray(w._base_upper, float).copy()
        roll = math.radians(float(self.s["fold_half"].get("roll_limit_deg", 0.0)))    # the wrist turns further
        low[4], high[4] = min(low[4], -roll), max(high[4], roll)
        q = np.clip(np.asarray(q, float), low, high)
        # fold_half.fast_ik (true): the Jacobian from one pose of the model instead of six (2026-11-26: a second
        # fold took 6-26 s to plan, nearly all of it here). false: the way it was
        fast = bool(self.s["fold_half"].get("fast_ik", False))
        r = self._residual(q, goal, approach, outward)
        damping = 1e-3
        stuck = 0
        for _ in range(60):
            if fast:
                r, J = self._residual_jacobian(q, goal, approach, outward)
            else:
                J = np.empty((len(r), 5))
                for k in range(5):
                    dq = np.zeros(5)
                    dq[k] = 1e-4
                    J[:, k] = (self._residual(q + dq, goal, approach, outward) - r) / 1e-4
            step = np.linalg.solve(J.T @ J + damping * np.eye(5), -J.T @ r)
            step *= min(1.0, 0.3 / max(np.max(np.abs(step)), 1e-12))      # at most 0.3 rad a step
            q_new = np.clip(q + step, low, high)
            r_new = self._residual(q_new, goal, approach, outward)
            if r_new @ r_new < r @ r:
                # at a standstill away from the goal (it gains less than 0.01 % a step, 6 steps running): this start
                # does not get there, and the rest of its 60 steps cannot change that (they could gain 0.5 % at
                # most). A point out of reach cost ~500 such starts of 60 steps each before it was given up: most
                # of the "thinking" before a second fold whose far edge the arm cannot reach (2026-11-26)
                stuck = stuck + 1 if r_new @ r_new > 0.9999 * (r @ r) else 0
                q, r, damping = q_new, r_new, max(damping / 3, 1e-6)
                if stuck >= 6 and (np.linalg.norm(r[:3]) > 0.002 or np.max(np.abs(r[3:])) > LEVER * math.radians(4)):
                    return None
            else:
                damping *= 5
                if damping > 1e3:
                    break
            if np.linalg.norm(r[:3]) < 0.001 and np.max(np.abs(r[3:])) < LEVER * math.radians(2):
                return q
        return None

    def _pan_towards(self, goal):
        """The shoulder pan that turns the arm towards the TABLE point goal."""
        target = self.arm_xyz(goal)
        base = self.to_table[:2, 3]
        want = math.atan2(goal[1] - base[1], goal[0] - base[0])

        def miss(pan):                           # the pan joint's sign convention: whichever points there
            p, _ = self.frame(np.array([pan, *POSTURES[0], 0.0]))
            got = math.atan2(p[1] - base[1], p[0] - base[0])
            return abs((got - want + math.pi) % (2 * math.pi) - math.pi)

        pan = math.atan2(target[1], target[0])
        return min((pan, -pan), key=miss)

    def solve(self, table_xyz, outward, seed, quick=False):
        """A pose with the TCP at table_xyz, the gripper as near straight down as the arm reaches (tilted in the
        arm's plane, out up to fold_half.max_tilt_deg, or back towards the base near it), and the fixed finger
        pointing `outward` (unit xy, TABLE). From the seed, then from a few other wrist rolls. q or None.
        quick: from the seed (and the nearest remembered pose) only, not the ~24 other starts: along a path, where
        the pose before is the start; a point it cannot reach then fails in a fraction of a second, not ~2 s."""
        goal = np.asarray(table_xyz, float)
        base = np.array([arm_config.base(self.arm)["x"], arm_config.base(self.arm)["y"]])
        dist = float(np.linalg.norm(goal[:2] - base))
        if dist > float(self.s["fold_half"].get("reach_max", 0.50)) or dist < 0.04:
            return None                          # beyond any reach: no search (it is the slow case)
        outward_n = np.asarray(outward, float) / max(float(np.linalg.norm(outward)), 1e-9)
        key_any, key = self._key(goal, outward_n), self._key(goal, outward_n, seed) + (("q",) if quick else ())
        if self._cache_on:
            if key_any in self._fails and not quick:
                return None
            hit = self._cache.get(key)
            if hit is not None:
                return np.array(hit, float)
        # the speed-ups (a remembered pose as the start, the tilt near the pose before's first) only for drags
        # (quick): the folds' grips keep the original search exactly (a fold missed and hit the table: 2026-11-24)
        hint = self.nearest(goal, outward_n) if (self._cache_on and quick) else None
        with self.lock:                      # one arm's thread at a time in PyBullet (not thread-safe)
            q = self._solve(goal, outward_n, seed, hint, quick)
        if self._cache_on:
            if q is None:
                if not quick:                    # a quick try is no proof it cannot be reached
                    self._fails.add(key_any)
            else:
                self._remember(key, q)
            self._new += 1
            if self._new >= 200:
                self.cache_save()
        return q

    def _solve(self, goal, outward, seed, hint=None, quick=False):
        base = np.array([arm_config.base(self.arm)["x"], arm_config.base(self.arm)["y"]])
        radial = goal[:2] - base
        radial = np.append(radial / max(np.linalg.norm(radial), 1e-9), 0.0)
        outward = np.asarray(outward, float) / np.linalg.norm(outward)
        seed = np.asarray(seed, float)
        seeds = [seed] + [np.append(seed[:4], math.radians(r)) for r in (0, 90, -90, 180)]
        pan = self._pan_towards(goal)
        seeds += [np.array([pan, *posture, math.radians(r)]) for posture in POSTURES for r in (0, 90, -90, 180)]
        max_tilt = float(self.s["fold_half"]["max_tilt_deg"])
        tilts = [0.0]
        for t in np.arange(5.0, max_tilt + 1e-6, 5.0):
            tilts += [float(t), -float(t)] if t <= 30 else [float(t)]
        first = seeds[:1] + ([np.asarray(hint, float)] if hint is not None else [])
        # the tilt the seed (the pose before, along a path) has first: neighbouring points need about the same,
        # and each tilt tried in vain is a whole search (most of a fold's planning time went there)
        try:
            ref = first[-1] if hint is not None else seed
            p0, R0 = self._frame(ref)
            if quick and float(np.linalg.norm(p0 - goal)) < 0.03:   # along a drag / a remembered pose next to it
                a0 = R0[:, 2]
                t0 = math.degrees(math.atan2(float(a0[:2] @ radial[:2]), -float(a0[2])))
                # straight down always first (a tilted gripper puts the fingertip off the point aimed at: folds
                # overshot, drags pressed off), then the tilts nearest the pose before's
                tilts = [0.0] + sorted((t for t in tilts if t != 0.0), key=lambda t: abs(t - t0))
        except Exception:                        # noqa: BLE001
            pass
        def attempt(tilt, starts):
            a = math.radians(tilt)
            approach = math.cos(a) * np.array([0.0, 0.0, -1.0]) + math.sin(a) * radial
            for start in starts:
                q = self._newton(goal, approach, outward, start)
                if q is not None:
                    return q
            return None

        for starts in ((first,) if quick else (first, seeds[1:])):   # the seed (and the nearest one) first
            for tilt in tilts:
                q = attempt(tilt, starts)
                if q is None:
                    continue
                # found at this tilt (tried near the pose before's first: quick): now as near straight down as it
                # reaches, 5 deg at a time towards 0 from here, each from the pose just found (the same answer as
                # trying the smallest tilts first, without their slow search: a tilted gripper puts the fingertip
                # off the point, folds overshot)
                t = tilt
                while quick and t != 0.0:            # (drags only: the folds keep the original search's answer)
                    nt = t - 5.0 if t > 0 else t + 5.0
                    if abs(nt) < 1e-9:
                        nt = 0.0
                    q2 = attempt(nt, [q])
                    if q2 is None:
                        break
                    q, t = q2, nt
                return q
        return None

    def tilt(self, q):
        """How far the gripper points from straight down [deg]."""
        from planning.kinematics import grasp_pose

        return float(grasp_pose(q)[1])

    def path(self, points, outward, seed):
        """Joint poses through TABLE points (n x 3), the fixed finger kept pointing `outward`. Raises RuntimeError."""
        out, q = [], np.asarray(seed, float)
        for p in points:
            q = self.solve(p, outward, q)
            if q is None:
                raise RuntimeError(f"{self.arm}: no pose at {np.round(p, 3)} (out of reach?)")
            out.append(q)
        return out

    def close(self):
        self.cache_save()
        self.world.close()


# ---------------------------------------------------------------------------------------------- planning
@dataclass
class ArmPlan:
    grip: Grip
    above: list                  # home -> over the grasp spot (one pose: the move there is a joint move)
    down: list                   # straight down to the expected contact - press_max (the press stops on contact)
    arch_up: list                # the arch up to its peak
    peak_xyz: np.ndarray
    contact_z: float             # the TCP's height when the fingertips touch the table
    notes: list = field(default_factory=list)


def contact_height(s, tilt_deg=0.0):
    """The TCP's height when the fingertips touch the cloth on the table, the gripper tilted tilt_deg from down."""
    from hardware.gripper import tip_below_grasp

    return tip_below_grasp() * math.cos(math.radians(tilt_deg)) + float(s["fold_half"]["cloth_thickness"])


def plan_arm(ik, grip, s, start_q):
    f = s["fold_half"]
    z0 = contact_height(s)
    xy = grasp_xy(grip.corner, grip.along, s)
    outward = -grip.along
    over = np.array([xy[0], xy[1], z0 + float(f["approach_height"])])
    above = ik.path([over], outward, start_q)
    steps = max(2, int(math.ceil((float(f["approach_height"]) + float(f["press_max"])) / 0.002)))
    line = [np.array([xy[0], xy[1], z]) for z in np.linspace(over[2], z0 - float(f["press_max"]), steps)]
    down = ik.path(line[1:], outward, above[-1])
    target_xy = grasp_xy(grip.target, grip.along, s)
    start = np.array([xy[0], xy[1], z0 - float(f["press_depth"])])
    end = np.array([target_xy[0], target_xy[1], z0 + float(f["place_above"])])
    pts = arch(start, end, float(f["arch_height"]), float(f["arch_peak"]), float(f["arch_width"]),
               float(f["step"]), part=(0.0, float(f["arch_peak"])))
    arch_up = ik.path(pts[1:], outward, down[-1])
    return ArmPlan(grip, above, down, arch_up, pts[-1], z0)


def plan_rest(ik, plan, target, s, seed):
    """From the peak to the (re-detected) target: the falling half of the arch, then the press line down."""
    f = s["fold_half"]
    target_xy = grasp_xy(target, plan.grip.along, s)
    outward = -plan.grip.along
    # how tilted the gripper must be over the target (far out it cannot point straight down): the contact height
    probe = ik.solve(np.array([target_xy[0], target_xy[1], plan.contact_z + float(f["place_above"])]), outward, seed)
    if probe is None:
        raise RuntimeError(f"{ik.arm}: the target ({target[0]:.3f}, {target[1]:.3f}) is out of reach")
    z_target = contact_height(s, ik.tilt(probe))
    end = np.array([target_xy[0], target_xy[1], z_target + float(f["place_above"])])
    pts = second_half(plan.peak_xyz, end, float(f["arch_height"]), float(f["arch_peak"]), float(f["arch_width"]),
                      float(f["step"]))
    arch_down = ik.path(pts[1:], outward, seed)
    steps = max(2, int(math.ceil((float(f["place_above"]) + float(f["press_max"])) / 0.002)))
    line = [np.array([target_xy[0], target_xy[1], z])
            for z in np.linspace(end[2], z_target - float(f["press_max"]), steps)]
    press = ik.path(line[1:], outward, arch_down[-1])
    lift_pt = np.array([target_xy[0], target_xy[1], z_target + float(f["lift"])])
    lift = ik.path([lift_pt], outward, press[0])
    return arch_down, press, lift


def look(camera, s, view=None, arms=None):
    """(the biggest cloth: the one folded, the perception's result). arms: (ArmModel, {arm: (q, gripper)}): the arms
    over the table at those joint angles are left out of the picture (perception/arm_model.py)."""
    from games.cloth_folding import analyse

    image, cloud = camera()
    while image is None:                     # the ZED's first grabs can be empty
        image, cloud = camera()
    exclude = arms[0].mask(arms[1], image.shape) if arms is not None and arms[0] is not None else None
    result = analyse(image, cloud, s, view, exclude=exclude)
    return pick_cloth(result, s), result


def cloth_xy(cloth, view=None):
    """A cloth's centre in the TABLE frame [m] (its corners' mean)."""
    return np.asarray(cloth.corners_table, float).mean(axis=0)


def pick_cloth(result, s=None, near=None, exclude=(), exclude_radius=0.12, skip_folded=False, max_jump=None,
               max_size=None, only_folded=False, colour=None):
    """The cloth to work on, its corners taken from its SEGMENTED region (segmented_quad): corners_mm /
    corners_table / corner_status are replaced, so the folds, the drags and the drawings use them, never the
    rectangle the perception fits or lays on from the known size (light glare on the mask's edge can put that one
    far off). Which cloth: with `near` (TABLE xy, or several points: the nearest of them counts), the one whose
    centre is nearest it (the cloth being worked on,
    followed from look to look; or the table's middle to start the next one); else the biggest. Cloths within
    exclude_radius of an `exclude` point (the folded ones parked in the corners) are not taken (colour: only that
    colour's, colours.known: the cloth being worked on followed by its colour), nor (skip_folded)
    any already folded to a quarter; with only_folded only those (workflow --only place: park a cloth folded
    before). Following a cloth: none bigger than max_size [m] (two cloths seen as one, e.g.
    joined through an arm over them) and none farther than max_jump [m] from `near` (another cloth)."""
    if not result.cloths:
        raise RuntimeError("no cloth seen")
    segment_all(result, s)                     # every cloth by its segmented region (what is in the way, too)
    cands = [c for c in result.cloths
             if not any(np.linalg.norm(cloth_xy(c) - np.asarray(e, float)) < exclude_radius for e in exclude)
             and not (skip_folded and c.state == "quarter") and not (only_folded and c.state != "quarter")]
    if colour is not None:                       # the cloth being worked on, known by its colour (colours.known)
        cands = [c for c in cands if c.colour == colour]
        if not cands:
            raise RuntimeError(f"the {colour} cloth being worked on is not seen ({len(result.cloths)} region(s) seen)"
                               f": not seen apart from the others")
    if max_size is not None:
        cands = [c for c in cands if max(c.size_mm) <= 1000.0 * max_size]
    anchors = None if near is None else np.asarray(near, float).reshape(-1, 2)   # one point, or several

    def dist(c):
        return float(np.min(np.linalg.norm(anchors - cloth_xy(c), axis=1)))

    if max_jump is not None and near is not None:
        cands = [c for c in cands if dist(c) <= max_jump]
    if not cands:
        if max_jump is not None:
            raise RuntimeError(f"the cloth being worked on is not seen apart from the others ({len(result.cloths)} "
                               f"region(s) seen)")
        if only_folded:
            raise RuntimeError(f"no folded (quarter) cloth seen to park ({len(result.cloths)} cloth(s) seen, "
                               f"none folded to a quarter or all parked)")
        raise RuntimeError(f"no cloth left to fold ({len(result.cloths)} seen, all folded or parked)")
    if near is None:
        cloth = max(cands, key=lambda c: c.area_mm2)
    else:
        cloth = min(cands, key=dist)
    return use_segmented(cloth, result.view, s)


def use_segmented(cloth, view, s=None):
    """The cloth with its corners (corners_mm, corners_table, centre) replaced by those of its SEGMENTED region
    (segmented_quad), the fitted / laid-on rectangle kept as fitted_corners_table; once per cloth."""
    if getattr(cloth, "segmented", False):
        return cloth
    smooth = 0.015
    if s is not None:
        smooth = float(s.get("fold", {}).get("mask_smooth", smooth))
    quad = segmented_quad(cloth, view, smooth)
    if quad is not None:
        from perception.cloth.detect import order_corners

        quad = order_corners(quad)
        cloth.fitted_corners_table = np.asarray(cloth.corners_table, float)
        cloth.corners_mm = quad
        cloth.corners_table = view.mm_to_table(quad)
        cloth.corner_status = ["seen"] * 4
        cloth.centre_mm = quad.mean(axis=0)
        cloth.segmented = True
    return cloth


def segment_all(result, s=None):
    """Every cloth of a look with its segmented corners (use_segmented): what is in the way, where there is room,
    the zone check all go by what the camera saw as cloth, never by the rectangle fitted from the known size (a
    cloth cut off or not square made that one reach where there was no cloth: 2026-11-23, a fold stopped for a
    zone that was clear)."""
    if result is not None and getattr(result, "view", None) is not None:
        for c in result.cloths:
            use_segmented(c, result.view, s)
    return result


def segmented_quad(cloth, view, smooth=0.015):
    """The cloth's four corners from its segmented region alone (top view mm, 4 x 2, round the cloth), or None: the
    mask opened with a disc `smooth` [m] across (bumps and specks from light glare go, the corners stay sharp
    enough), its outline's convex hull, and of the hull's points the four that enclose the largest area. Nothing
    is assumed about the cloth's size."""
    import itertools

    import cv2

    mask = getattr(cloth, "mask", None)
    if mask is None or view is None or not mask.any():
        return None
    k = max(3, int(round(1000.0 * smooth * view.ppm)) | 1)
    clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    pts = cv2.approxPolyDP(hull, 0.004 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(float)
    if len(pts) < 4:
        return None
    if len(pts) > 40:                                  # keep the search small: every few hull points
        pts = pts[np.linspace(0, len(pts) - 1, 40).astype(int)]
    combos = np.array(list(itertools.combinations(range(len(pts)), 4)))
    q = pts[combos]                                    # (n, 4, 2), in hull order: a convex quadrilateral
    x, y = q[..., 0], q[..., 1]
    area = 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1))
    best = q[int(np.argmax(area))]
    return view.to_mm(best)


def outline_corners(cloth, view):
    """The corners of the cloth as SEGMENTED (TABLE xy, n x 2): the vertices of its outline's convex hull,
    simplified to a polygon. Straight from the mask, not the rectangle fitted or completed from the known size."""
    import cv2

    outline = getattr(cloth, "outline_mm", None)
    if outline is None or view is None or len(outline) < 3:
        return np.zeros((0, 2))
    hull = cv2.convexHull(np.asarray(outline, np.float32))
    poly = cv2.approxPolyDP(hull, 0.015 * cv2.arcLength(hull, True), True).reshape(-1, 2)
    return view.mm_to_table(poly)


def retarget(old, cloth, held=(), window=0.15, view=None, held_radius=0.08, taken=()):
    """The far corner in a new look (TABLE xy): the corner of the SEGMENTED outline (outline_corners; with no view,
    the detected corners that are "seen") nearest `old` within `window` [m], not within held_radius of a carried
    corner (`held`, xy: the flap held up shows in the mask too) nor one another arm took (`taken`).
    (corner, True), or (old, False) when the segmentation has none there."""
    if view is not None:
        cands = list(outline_corners(cloth, view))
    else:
        cands = [c for c, st in zip(np.asarray(cloth.corners_table, float), cloth.corner_status) if st == "seen"]
    best, best_d, found = np.asarray(old, float), float(window), False
    for c in cands:
        if any(np.linalg.norm(c - np.asarray(h, float)) < held_radius for h in held):
            continue
        if any(np.linalg.norm(c - np.asarray(t, float)) < 1e-6 for t in taken):
            continue
        d = float(np.linalg.norm(c - old))
        if d < best_d:
            best, best_d, found = np.asarray(c, float), d, True
    return best, found


# ---------------------------------------------------------------------------------------------- the real arms
def read_current_ma(robot, motor):
    from hardware.gripper import GRIPPER_MA_PER_UNIT

    raw = int(robot.bus.read("Present_Current", motor, normalize=False))
    return (raw & 0x7FFF) * GRIPPER_MA_PER_UNIT


def send_pose(robot, q, gripper=None):
    """One joint command (no waiting), as hardware/arm.py send_joints builds it."""
    from hardware.arm import ARM_JOINTS, robot_arm
    from hardware.joint_offsets import motor_position_deg

    action = {f"{name}.pos": motor_position_deg(name, math.degrees(v), robot_arm(robot))
              for name, v in zip(ARM_JOINTS, q)}
    if gripper is not None:
        action["gripper.pos"] = float(gripper)
    robot.send_action(action)


def press(robot, line, s, log, dt=0.05, on_pose=None):
    """Down the line pose by pose until the motors' current rises (the fingers on the table), then press_depth more.
    Returns the pose it stopped at."""
    f = s["fold_half"]
    motors = ("shoulder_lift", "elbow_flex", "wrist_flex")
    baseline = None
    rise = 0
    extra = int(round(float(f["press_depth"]) / 0.002))
    for i, q in enumerate(line):
        send_pose(robot, q)
        if on_pose is not None:
            on_pose(q)
        time.sleep(dt)
        currents = np.array([read_current_ma(robot, m) for m in motors])
        if baseline is None or i < 3:
            baseline = currents if baseline is None else 0.7 * baseline + 0.3 * currents
            continue
        rise = rise + 1 if np.max(currents - baseline) > float(f["contact_ma"]) else 0
        if rise >= 2:
            stop = min(i + extra, len(line) - 1)
            for qq in line[i + 1: stop + 1]:
                send_pose(robot, qq)
                if on_pose is not None:
                    on_pose(qq)
                time.sleep(dt)
            log(f"  contact at step {i} ({np.round(currents - baseline):} mA over the start), pressed to step {stop}")
            return line[stop]
    log("  no contact seen: pressed to the line's end (press_max)")
    return line[-1]
