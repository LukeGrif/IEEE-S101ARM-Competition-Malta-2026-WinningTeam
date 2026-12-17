"""Closed-form inverse kinematics for the SO-101 (and any arm with its layout): a vertical pan, then three parallel
joints (shoulder_lift, elbow_flex, wrist_flex), then the wrist roll, which every plan keeps fixed.

    ik = AnalyticIK(world.checker)                     # planning/ik.py ModifiedFRPSOIK: the model, limits, collisions
    result = ik.solve(target, target_orientation, start_q, position_tolerance_m, orientation_tolerance_rad)

How: the pan turns the arm's plane onto the target (the grasp point sits a fixed distance beside that plane for a
given wrist roll); in the plane, for each gripper tilt psi (scanned every SCAN_DEG over the whole turn), the wrist
point is fixed and shoulder_lift + elbow_flex are a two-link problem with two exact answers (elbow up and down);
wrist_flex is what is left of psi. Every answer within the joint limits is checked by forward kinematics (position
and orientation within tolerance) and the one nearest the start pose first is checked for collisions: the
first collision-free one is returned. No answer: None at once (a point out of reach costs ~10 ms, not seconds).

The link geometry is measured from the robot model by forward kinematics (planning/ik.py's PyBullet body), not
typed in, so it follows the URDF. Returns planning/ik.py IKResult like ModifiedFRPSOIK.solve.
"""
from __future__ import annotations

import math

import numpy as np
import pybullet as p

from planning.ik import IKResult

SCAN_DEG = 1.0              # the gripper tilts tried in the plane, every this many degrees over the whole turn
NEAR_STEPS = 2              # no pose at the target: points around it at half and all of the position tolerance
_dirs = [np.array(v, float) for v in [(0, 0, 1), (1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
                                      (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, -1)]]
NEAR_DIRECTIONS = [v / np.linalg.norm(v) for v in _dirs]     # up first, then level, then down
SAME_DEG = 2.0              # a candidate this close (every joint) to one that collided is not checked again


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class AnalyticIK:
    def __init__(self, checker):
        """checker: planning/ik.py ModifiedFRPSOIK (joint_indices in the order pan, shoulder_lift, elbow_flex,
        wrist_flex, wrist_roll; ee_link_index the grasp point)."""
        self.checker = checker
        self.robot, self.c = checker.robot_id, checker.physics_client_id
        self.joints = list(checker.joint_indices)
        if len(self.joints) != 5:
            raise ValueError("AnalyticIK needs the five arm joints: pan, shoulder_lift, elbow_flex, wrist_flex, roll")
        self._geometry = {}                     # wrist roll (rounded) -> the measured geometry for it

    # ------------------------------------------------------------------------------------------ the geometry
    def _frame(self, link):
        state = p.getLinkState(self.robot, link, computeForwardKinematics=True, physicsClientId=self.c)
        return np.asarray(state[4], float), state[5]

    def _axis(self, joint):
        """The joint's axis in the world, at the current pose (PyBullet gives it in the child link's frame)."""
        local = p.getJointInfo(self.robot, joint, physicsClientId=self.c)[13]
        _, orn = self._frame(joint)
        rot = np.asarray(p.getMatrixFromQuaternion(orn), float).reshape(3, 3)
        axis = rot @ np.asarray(local, float)
        return axis / np.linalg.norm(axis)

    def geometry(self, roll):
        key = round(float(roll), 6)
        g = self._geometry.get(key)
        if g is not None:
            return g
        self.checker._set_joint_state([0.0, 0.0, 0.0, 0.0, float(roll)])
        pan, lift, elbow, flex, _ = self.joints
        origin, _ = self._frame(pan)
        pan_axis = self._axis(pan)
        n = self._axis(lift)                                    # the plane's normal: shoulder_lift's axis
        signs = [1.0] + [float(np.sign(self._axis(j) @ n)) for j in (elbow, flex)]
        if min(abs(self._axis(j) @ n) for j in (elbow, flex)) < 0.999 or abs(n[2]) > 1e-3 or abs(pan_axis[2]) < 0.999:
            raise ValueError("AnalyticIK: the joint axes are not a vertical pan and three parallel horizontal ones")
        e2 = np.array([0.0, 0.0, 1.0])
        e1 = np.cross(e2, n)                                    # (e1, e2, n) right-handed: +angle turns about n
        flat = lambda x: np.array([(x - origin) @ e1, (x - origin) @ e2])
        s, e, w = (flat(self._frame(j)[0]) for j in (lift, elbow, flex))
        tip, _ = self._frame(self.checker.ee_link_index)
        t = flat(tip)
        g = {"origin": origin, "pan_sign": float(np.sign(pan_axis[2])), "e1": e1, "n": n,
             "lateral": float((tip - origin) @ n), "s": s, "a": e - s, "b": w - e, "c": t - w, "signs": signs}
        self._geometry[key] = g
        return g

    # ------------------------------------------------------------------------------------------- the answers
    def candidates(self, target, roll):
        """Every joint pose (N x 5, wrist roll = roll) that puts the grasp point at target, one per gripper tilt
        and elbow branch (no limits or collisions checked). Empty when the target is out of reach."""
        g = self.geometry(roll)
        h = np.asarray(target, float) - g["origin"]
        flat_sq = h[0] ** 2 + h[1] ** 2 - g["lateral"] ** 2
        if flat_sq <= 0.0:
            return np.empty((0, 5))
        a, b, c = g["a"], g["b"], g["c"]
        la, lb = float(np.hypot(*a)), float(np.hypot(*b))
        shift = math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])
        psi_all = np.radians(np.arange(-180.0, 180.0, SCAN_DEG))
        rows = []
        # the plane can be turned onto the target two ways (the target ahead of the plane's axis or behind it)
        for u in (math.sqrt(flat_sq), -math.sqrt(flat_sq)):
            # the pan: (u e1 + lateral n) turned by it must point at the target's horizontal direction
            reach = u * g["e1"] + g["lateral"] * g["n"]
            pan = g["pan_sign"] * _wrap(math.atan2(h[1], h[0]) - math.atan2(reach[1], reach[0]))
            goal = np.array([u, h[2]])
            cos_p, sin_p = np.cos(psi_all), np.sin(psi_all)
            wrist = goal[None, :] - np.stack([cos_p * c[0] - sin_p * c[1], sin_p * c[0] + cos_p * c[1]], axis=1)
            d = wrist - g["s"][None, :]
            cos_x = ((d ** 2).sum(axis=1) - la ** 2 - lb ** 2) / (2 * la * lb)
            ok = np.abs(cos_x) <= 1.0
            if not ok.any():
                continue
            d, psi, cos_x = d[ok], psi_all[ok], cos_x[ok]
            for branch in (1.0, -1.0):                          # elbow up and elbow down
                gamma = branch * np.arccos(cos_x) - shift       # the elbow's angle in the plane
                reach_x = a[0] + np.cos(gamma) * b[0] - np.sin(gamma) * b[1]
                reach_y = a[1] + np.sin(gamma) * b[0] + np.cos(gamma) * b[1]
                lift = np.arctan2(d[:, 1], d[:, 0]) - np.arctan2(reach_y, reach_x)
                flex = psi - lift - gamma
                rows.append(np.column_stack([np.full(len(psi), pan), _wrap(lift), _wrap(g["signs"][1] * gamma),
                                             _wrap(g["signs"][2] * flex), np.full(len(psi), float(roll))]))
        return np.vstack(rows) if rows else np.empty((0, 5))

    def solve(self, target_position, target_orientation=None, start_q=None, position_tolerance_m=0.005,
              orientation_tolerance_rad=math.radians(30.0), allowed_collision_body_ids=()) -> IKResult | None:
        """The collision-free pose with the grasp point at target_position and the gripper nearest
        target_orientation (within orientation_tolerance_rad; None: any, then nearest start_q); None if there is
        none. As the numeric IK, the grasp point may be up to position_tolerance_m off the target: when the target
        itself has no collision-free pose, points around it are tried, nearest first (NEAR_STEPS shells of
        NEAR_DIRECTIONS directions, the upward ones first). The model is left at the returned pose."""
        target = np.asarray(target_position, float)
        result = self._solve_at(target, target, target_orientation, start_q, position_tolerance_m,
                                orientation_tolerance_rad, allowed_collision_body_ids)
        if result is not None:
            return result
        for k in range(1, NEAR_STEPS + 1):
            radius = position_tolerance_m * k / NEAR_STEPS * 0.95
            for direction in NEAR_DIRECTIONS:
                result = self._solve_at(target + radius * direction, target, target_orientation, start_q,
                                        position_tolerance_m, orientation_tolerance_rad, allowed_collision_body_ids)
                if result is not None:
                    return result
        return None

    def _solve_at(self, aim, target, target_orientation, start_q, position_tolerance_m, orientation_tolerance_rad,
                  allowed_collision_body_ids) -> IKResult | None:
        """The best collision-free pose with the grasp point at `aim` (within position_tolerance_m of `target`)."""
        checker = self.checker
        roll = checker.fixed_joint_offsets.get(4, None)
        if roll is None:
            roll = float(start_q[4]) if start_q is not None else 0.0
        q_all = self.candidates(aim, roll)
        if not len(q_all):
            return None
        # a joint angle may also be reached one turn further: take the one within the limits nearest the start
        start = np.asarray(start_q if start_q is not None else q_all[0], float)
        for j in range(4):
            for turn in (-2 * np.pi, 2 * np.pi):
                moved = q_all[:, j] + turn
                inside = (moved >= checker.lower[j]) & (moved <= checker.upper[j])
                better = inside & ((q_all[:, j] < checker.lower[j]) | (q_all[:, j] > checker.upper[j])
                                   | (np.abs(moved - start[j]) < np.abs(q_all[:, j] - start[j])))
                q_all[better, j] = moved[better]
        within = np.all((q_all >= checker.lower) & (q_all <= checker.upper), axis=1)
        q_all = q_all[within]
        scored = []
        for q in q_all:
            checker._set_joint_state(q)
            position_error, orientation_error = checker._pose_errors(target, target_orientation)
            if position_error > position_tolerance_m:
                continue
            if orientation_error is not None and orientation_error > orientation_tolerance_rad:
                continue
            closeness = float(np.abs(q[:4] - start[:4]).sum())
            scored.append(((orientation_error or 0.0), closeness, position_error, q))
        # the pose nearest the start first (the previous waypoint's: the arm moves on smoothly, as the numeric IK
        # searching from there does; a far pose swings the arm between the path's collision checks), the gripper
        # within its posture's tolerance; of two as near, the one nearer the posture
        scored.sort(key=lambda row: (row[1], row[0]))
        blocked, count, same = np.empty((len(scored), 5)), 0, math.radians(SAME_DEG)
        for orientation_error, _, position_error, q in scored:
            # the candidates are 1 deg of gripper tilt apart: next to one that collided, they nearly always do too
            if count and np.abs(blocked[:count] - q).max(axis=1).min() < same:
                continue
            if not checker.state_is_collision_free(q, allowed_collision_body_ids):
                blocked[count] = q
                count += 1
            else:
                checker._set_joint_state(q)
                oe = None if target_orientation is None else orientation_error
                return IKResult(joint_positions=q.copy(), position_error_m=position_error, orientation_error_rad=oe,
                                cost=position_error + 0.05 * (oe or 0.0), iterations=0, collision_free=True,
                                success=True)
        return None
