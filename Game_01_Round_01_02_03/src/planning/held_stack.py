"""Place a held Game 3 cube from its measured grasp frame."""
import math
import time

import numpy as np

from core.arms import arm_from_table
from planning.kinematics import grasp_frame


def cube_rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def fit_held_centre(polygons, project, predicted, rotation, side):
    """Fit a held cube's translation near its FK prediction in the calibrated RGB image."""
    offsets = np.array([(x, y, z) for x in (-2, -1, 0, 1, 2)
                        for y in (-2, -1, 0, 1, 2) for z in (-2, -1, 0, 1, 2)])
    corners = np.array([[x, y, z] for x in (-side/2, side/2)
                        for y in (-side/2, side/2) for z in (-side/2, side/2)]) @ rotation.T
    angles = np.arange(16) * math.tau / 16
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    near = project(np.asarray(predicted)[None])[0]
    masks = [np.asarray(p, float).reshape(-1, 2) for p in polygons if p is not None and len(p) >= 3]
    masks = [p for p in masks if np.isfinite(p).all() and np.linalg.norm(p.mean(axis=0)-near) < 55]
    if not masks:
        return None
    observed = np.array([(p @ normals.T).max(axis=0) for p in masks])
    centre = np.asarray(predicted)
    for step in (.006, .002):
        positions = centre + offsets * step
        xyz = positions[:, None, :] + corners
        px = project(xyz.reshape(-1, 3)).reshape(len(positions), len(corners), 2)
        bounds = (px @ normals.T).max(axis=1)
        residual = np.mean((bounds[:, None] - observed[None])**2, axis=-1)
        residual += .00015 * np.sum((1000*(positions-predicted))**2, axis=1)[:, None]
        i, j = np.unravel_index(np.argmin(residual), residual.shape)
        centre = positions[i]
    target = observed[j]

    def silhouette(position):
        return (project(position + corners) @ normals.T).max(axis=0)

    for _ in range(4):
        outline = silhouette(centre)
        jacobian = np.column_stack([(silhouette(centre + step) - outline) / .001
                                    for step in np.eye(3) * .001])
        shift, _, rank, _ = np.linalg.lstsq(jacobian, target - outline, rcond=None)
        if rank != 3 or not np.isfinite(shift).all() or np.linalg.norm(shift) > .015:
            return None
        centre = centre + shift
    error = np.mean((silhouette(centre) - target)**2)
    return centre if error < 16 and np.linalg.norm(centre - predicted) < .018 else None


def plan_held_stack(task, start, obstacles, args):
    from planning.pick_planner import add_column, add_other_arm, direct_route, planning_world, straight_line

    shape = task.shape
    side = shape["cube_side"]
    posture = shape["held_posture"]
    offset = np.asarray(shape["held_offset"])
    cube_local = np.asarray(shape["held_rotation"])
    to_arm = arm_from_table(task.arm)
    support = (to_arm @ [*shape["handoff_to"], shape["tower_support"], 1.])[:3]
    vertical = to_arm[:3, 2]
    desired_x = to_arm[:3, 0]
    desired_y = to_arm[:3, 1]
    world = planning_world(task.arm, start, args, gripper_open=shape["held_opening"] / 100.)
    world.path_mode = "direct"
    world.deadline = time.monotonic() + 4.
    bodies = [add_other_arm(world, to_arm, arm, q) for arm, q in obstacles["arms"].items() if arm != task.arm]
    bodies = [body for body in bodies if body is not None]
    if shape["tower_support"] > 0:
        bodies.append(add_column(world, *support[:2], side * .4,
                                 max(.001, support[2] - world.checker.collision_margin_m)))

    def pose_at(clearance, initial, adjust_roll):
        q = list(initial)
        target = support + vertical * (side/2 + clearance)
        for _ in range(7):
            world.set_start(q)
            _, rotation = grasp_frame(q)
            oriented = rotation @ cube_local
            projection = oriented.T @ vertical
            half_height = side/2 * np.sum(np.abs(projection))
            tcp = target + vertical*(half_height-side/2) - rotation @ offset
            pose = world.find_pose(tcp, args.seed, tolerance=.003, posture=posture)
            if pose is None or not pose.success:
                return None
            q = list(pose.joint_positions)
            if adjust_roll:
                _, rotation = grasp_frame(q)
                axis = (rotation @ cube_local)[:, 0]
                yaw = math.atan2(axis @ desired_y, axis @ desired_x)
                error = (yaw + math.pi/4) % (math.pi/2) - math.pi/4
                if abs(error) > math.radians(3):
                    probe = list(q)
                    probe[4] += .01
                    _, probe_rotation = grasp_frame(probe)
                    probe_axis = (probe_rotation @ cube_local)[:, 0]
                    next_yaw = math.atan2(probe_axis @ desired_y, probe_axis @ desired_x)
                    slope = ((next_yaw-yaw+math.pi) % math.tau-math.pi)/.01
                    if abs(slope) < .3:
                        return None
                    low, high = world.roll_limits()
                    equivalent = [q[4] - (error + k*math.pi/2)/slope for k in range(-3, 4)]
                    valid = [roll for roll in equivalent if low <= roll <= high]
                    if not valid:
                        return None
                    q[4] = min(valid, key=lambda roll: abs(roll-q[4]))
                    continue
            actual, rotation = grasp_frame(q)
            oriented = rotation @ cube_local
            half_height = side/2 * np.sum(abs(oriented.T @ vertical))
            actual_bottom = actual + rotation @ offset - vertical * half_height
            if (np.linalg.norm(actual_bottom - support - vertical*clearance) <= .004
                    and max(abs(oriented.T @ vertical)) >= math.cos(math.radians(8))):
                return q
        return None

    tcp, rotation = grasp_frame(start)
    centre = tcp + rotation @ offset
    world.hold(start, [centre[0], centre[1], centre[2]-side/2], side/math.sqrt(2), side, bodies)
    place = pose_at(.003, start, posture == "down")
    if place is None:
        raise RuntimeError("no centred, level stack pose")
    above = pose_at(.045, place, False)
    if above is None:
        raise RuntimeError("no pose above the centred stack")
    turned = list(start)
    turned[4] = place[4]
    if not world.turn_is_free(start, turned):
        raise RuntimeError("held cube cannot turn clear of the scene")
    world.set_start(turned)
    carry = direct_route(world, turned, above, posture, args.seed)
    descent = straight_line(world, above, place, posture, args.seed, tolerance=.003)
    if carry is None or descent is None:
        raise RuntimeError("no clear carry or vertical descent to the stack")
    world.drop_held()
    world.set_gripper(shape["drop_opening"] / 100.)
    retreat = straight_line(world, place, above, posture, args.seed, tolerance=.003)
    if retreat is None:
        raise RuntimeError("no clear withdrawal from the stack")
    return [("over handoff", [list(start), *carry.path]), ("place", descent), ("leave handoff", retreat)], 0.
