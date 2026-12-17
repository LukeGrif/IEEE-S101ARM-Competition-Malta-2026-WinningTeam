"""Planning a sequence of points for one arm: every waypoint's pose (M-FRPSO IK) and the collision-free path to it
(RRT-Connect), in the planning world of planning/sim.py (the table, and what add_column / add_other_arm put in it).

    plans = plan_sequence(world, start_q, [("above", xyz), ("grasp", xyz)], seed)      # [(label, joint path)]
    add_column(world, x, y, radius, height)             # an object standing on the table, as an obstacle
    add_other_arm(world, to_arm, other, q)              # the other arm, as an obstacle
"""
import math

import numpy as np

from core import arms as arm_config
from planning.sim import JOINTS, URDF_FILE

PRECISE = 0.012        # m: how close the grasp must be at most
GRASP_TIGHT = 0.005    # m: the grasp is first tried this close (one start), PRECISE only when that fails: a top-down
                       # pose far out often settles short along the reach, which a 12 mm allowance hid
ROUGH = 0.03           # m: the in-between points (above, lift, over) only need to be about right
SEED_TRIES = 3         # a failed point is tried again from other random starts


def plan_sequence(world, start_q, waypoints, seed, postures=None, seed_tries=None, on_reached=None):
    """Plan start -> each waypoint in turn. waypoints: [(label, xyz in the arm frame)] or
    [(label, xyz, tolerance m)]; without a tolerance the grasp is PRECISE and every other point ROUGH.
    postures: {label: [gripper postures to try, in order]} ("horizontal", "down", "free"; planning.sim.World.find_pose),
    seed_tries: random starts per point (default SEED_TRIES); a failed start costs ~1.5 s, a pose that exists
    is found in ~10 ms.
    default horizontal. Returns [(label, path)] or raises RuntimeError naming the step that failed."""
    q = np.array(start_q, float)
    q[4] = world.start_q[4]          # wrist roll is fixed at its value when the world was built
    plans = []
    for waypoint in waypoints:
        label, xyz = waypoint[:2]
        if len(waypoint) > 2:
            tolerances = [waypoint[2]]
        else:   # aim precisely; only the in-between points fall back to ROUGH when that fails
            tolerances = [GRASP_TIGHT, PRECISE] if label == "grasp" else [PRECISE, ROUGH]
        world.start_q = q.tolist()
        result = None
        print(f"    planning '{label}' ...", flush=True)
        for posture in (postures or {}).get(label, ["horizontal"]):
            for tolerance in tolerances:
                tries = SEED_TRIES if seed_tries is None else seed_tries
                if label == "grasp" and tolerance == GRASP_TIGHT and len(tolerances) > 1:
                    tries = 1                   # one quick try at the tight one; a failed start costs ~1.5 s
                for attempt in range(tries):
                    result = world.find_pose(xyz, seed + attempt, tolerance=tolerance, posture=posture)
                    if result is not None and result.success:
                        break
                if result is not None and result.success:
                    if tolerance != tolerances[0]:
                        print(f"  '{label}': {1000 * result.position_error_m:.0f} mm off (allowed for this point)")
                    break
            if result is not None and result.success:
                if posture != "horizontal":
                    print(f"    '{label}': gripper {posture}")
                break
        if result is None or not result.success:
            err = "" if result is None else f" (best {1000 * result.position_error_m:.0f} mm off)"
            raise RuntimeError(f"no pose for '{label}' at {np.round(xyz, 3)}{err}")
        if label == "grasp":                    # where the planned grasp really is, from the model
            world.show(result.joint_positions)
            off = world.tcp() - np.asarray(xyz, float)
            out = np.asarray(xyz[:2], float) / max(np.linalg.norm(xyz[:2]), 1e-9)   # the arm frame: base at 0
            along = 1000 * float(off[:2] @ out)
            across = 1000 * float(off[:2] @ np.array([-out[1], out[0]]))
            print(f"    planned grasp: {1000 * np.linalg.norm(off):.0f} mm from the object's centre "
                  f"({abs(along):.0f} mm {'beyond' if along > 0 else 'short'} along the reach, {abs(across):.0f} mm "
                  f"{'left' if across > 0 else 'right'}, {1000 * off[2]:+.0f} mm in height)")
        route = world.find_path(result.joint_positions, seed)
        if route is None:
            raise RuntimeError(f"no collision-free path to '{label}'")
        plans.append((label, route.path))
        q = np.asarray(route.path[-1], float)
        if on_reached is not None:
            on_reached(label, q)                 # e.g. from the grasp on, the gripper holds the object
    return plans


def add_column(world, x, y, radius, height):
    """A cylinder from the table up to `height` at (x, y) in the arm frame (an object next to the one being
    picked: its size, any orientation), as an obstacle for the planners."""
    import pybullet as p

    c = world.client
    col = p.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=height, physicsClientId=c)
    vis = p.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=height, rgbaColor=[0.6, 0.4, 0.2, 0.5],
                              physicsClientId=c)
    body = p.createMultiBody(0, col, vis, basePosition=[x, y, height / 2], physicsClientId=c)
    world.checker.obstacle_body_ids.append(body)
    getattr(world, "extra_bodies", []).append(body)
    return body

def _quaternion(R):
    """3 x 3 rotation -> PyBullet quaternion (x, y, z, w)."""
    R = np.asarray(R, float)
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [x, y, z, w]


def add_other_arm(world, to_arm, other, q):
    """The other arm's robot model at its base and joint angles q, as an obstacle (it is not planned). A reused
    world keeps the model between plans (world.other_arms) and only moves it."""
    import pybullet as p

    c = world.client
    # the other arm's base frame in this arm's frame: its whole base pose (x, y, yaw, and z / roll / pitch when the
    # calibration fitted them)
    T = to_arm @ np.linalg.inv(arm_config.arm_from_table(other))
    position, orientation = [float(v) for v in T[:3, 3]], _quaternion(T[:3, :3])
    kept = getattr(world, "other_arms", None)
    if kept is not None and other in kept:
        body = kept[other]
        p.resetBasePositionAndOrientation(body, position, orientation, physicsClientId=c)
    else:
        body = p.loadURDF(str(URDF_FILE), basePosition=position, baseOrientation=orientation, useFixedBase=True,
                          physicsClientId=c)
        if kept is not None:
            kept[other] = body
    index = {p.getJointInfo(body, i, physicsClientId=c)[1].decode(): i
             for i in range(p.getNumJoints(body, physicsClientId=c))}
    for name, value in zip(JOINTS, q):
        p.resetJointState(body, index[name], float(value), physicsClientId=c)
    world.checker.obstacle_body_ids.append(body)
    return body
