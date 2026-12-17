"""One follower arm. Race Game 1 plans from the same camera vote and execute one."""
import math
from contextlib import nullcontext
import time
from concurrent.futures import FIRST_COMPLETED, wait
from concurrent.futures.process import BrokenProcessPool

import cv2
import numpy as np

from core import arms
from hardware import gripper as jaw
from hardware.arm import go_home
from planning.footprints import object_stl
from planning.pick_planner import HOME_Q
from state_machine.coordinator import TO_HANDOFF, Task
from state_machine.simple_round import shape_mark


# Distances in metres: tune the fixed finger aim separately from how far the moving jaw opens.
FIXED_FACE_CLEARANCE = .008
OPENING_INCREASE = .026
SIDE_OPENING_EXTRA_MM = 10.0
TOWER_CLEARANCE = .042


def cube_mark(arm, obj, small, normal, grip_margin):
    stl = object_stl(obj)
    side = jaw.object_footprint(stl)[0]
    face_known = obj.get("yaw") is not None
    # Previously a face-aligned cube had 5 mm total clearance between the two jaws.
    gap = side + .005 + OPENING_INCREASE
    cmd = jaw.command_for_tip_gap(arm, gap) if face_known else None
    if cmd is None:
        opening = small.get("cube", small.get(None)) if obj["size"] == "small" else normal
        if opening is None:
            opening = jaw.open_command(jaw.object_width(stl), grip_margin)
        measured = jaw.real_tip_gap(arm, opening)
        if measured is not None:
            cmd = jaw.command_for_tip_gap(arm, measured + OPENING_INCREASE)
        else:
            # Without caliper data widen the previous opening using the URDF fingertip curve.
            angles, gaps, (low, high) = jaw.model_tip_table()
            current = low + opening / 100 * (high - low)
            wider = np.interp(jaw.model_tip_gap(current) + OPENING_INCREASE, gaps, angles)
            cmd = max(opening, 100 * (wider - low) / (high - low))
    mark = shape_mark(obj, lambda _: cmd)
    mark["cube_side"] = side
    mark["avoid_table_contact"] = True
    if arm == "follower_blue":
        mark["deep_pick_only"] = True
    mark["side_opening_extra_mm"] = SIDE_OPENING_EXTRA_MM
    if face_known:
        mark["fixed_face_clearance"] = FIXED_FACE_CLEARANCE
    return mark


def candidates(objects, tower, base, reach, placed, missed, tower_image, prefer_tower=None):
    result = []
    for obj in objects:
        if obj["name"] != "cube" or obj.get("size") not in ("small", "large"):
            continue
        xy = obj["xyz"][:2]
        if math.dist(xy, base) > reach or any(math.dist(xy, old) < .015 for old in missed):
            continue
        if placed:
            if math.dist(xy, tower) <= TOWER_CLEARANCE or (obj.get("pixel") is not None and
                    cv2.pointPolygonTest(tower_image, tuple(map(float, obj["pixel"])), False) >= 0):
                continue
            polygon = obj.get("polygon")
            if polygon is not None and len(polygon) >= 3:
                mask = cv2.convexHull(np.asarray(polygon, dtype=np.float32).reshape(-1, 2))
                area = cv2.contourArea(mask)
                overlap, _ = cv2.intersectConvexConvex(mask, tower_image)
                if area > 0 and overlap >= .25 * area:
                    continue
        result.append(obj)
    # All candidates are submitted; favour near the tower first, then short reaches.
    prefer_tower = placed < 2 if prefer_tower is None else prefer_tower
    return sorted(result, key=lambda o: math.dist(o["xyz"][:2], tower if prefer_tower else base))


def edge_order(cubes, objects, base):
    """Try exposed cubes first and favour shorter reaches among equally exposed picks."""
    xy = np.asarray([obj["xyz"][:2] for obj in objects], dtype=float).reshape(-1, 2)

    def rank(cube):
        position = cube["xyz"][:2]
        distances = np.linalg.norm(xy - position, axis=1)
        neighbours = distances[(distances > .001) & (distances < .055)]
        return len(neighbours), -min(neighbours, default=.055), math.dist(position, base)

    return sorted(cubes, key=rank)


def first_plan(planner, tasks, joints, obstacles, args, workers, stop, stale=lambda: False):
    futures = {}
    ranking = {}
    try:
        for rank, task in enumerate(tasks):
            future = planner.submit(task, joints, obstacles, args, task.shape["handoff_to"])
            futures[future], ranking[future] = task, rank
        deadline = time.monotonic() + 15 + math.ceil(len(tasks)/workers) * (args.plan_timeout + 1)
        while futures and not stop.is_set() and not stale():
            if time.monotonic() > deadline:
                planner.abort()
                print("Planner batch timed out; restarted its workers", flush=True)
                break
            ready, _ = wait(futures, timeout=.15, return_when=FIRST_COMPLETED)
            for future in sorted(ready, key=ranking.get):
                task = futures.pop(future)
                try:
                    plans, z, _ = future.result()
                except RuntimeError as exc:
                    if isinstance(exc, BrokenProcessPool):
                        raise
                    detail = (getattr(exc, "progress", {}) or {}).get("error") or str(exc)
                    print(f"  Rejected {task.shape['label']} at {task.shape['xyz'][:2]}: {detail}", flush=True)
                    continue
                return {"task": task, "plans": plans, "grasp_z": z}
    except BrokenProcessPool:
        planner.restart()
        print("Planner process exited; taking a fresh look", flush=True)
    finally:
        for future in futures:
            future.cancel()  # already-running plans can finish; their results are discarded
    return None


def plan_in_pick_order(planner, tasks, joints, obstacles, args, workers, stop, missed):
    """Race one batch of edge picks at a time, then retry missed cubes in queue order."""
    groups = {}
    for task in tasks:
        xy = task.shape["xyz"][:2]
        rank = next((i for i, old in enumerate(missed, 1) if math.dist(xy, old) < .015), 0)
        groups.setdefault(rank, []).append(task)
    for rank in sorted(groups):
        if stop.is_set():
            break
        group = groups[rank]
        for index in range(0, len(group), workers):
            if stop.is_set():
                return None
            plan = first_plan(planner, group[index:index + workers], joints, obstacles, args, workers, stop)
            if plan is not None:
                return plan
    return None


def record_pick(missed, target, success):
    xy = tuple(target["xyz"][:2])
    missed[:] = [old for old in missed if math.dist(xy, old) >= .015]
    if not success:
        missed.append(xy)


def retry_motion(action, label, stop, report):
    while not stop.is_set():
        if action():
            return True
        report(f"{label}; retrying")
        stop.wait(.4)
    return False


def home(w, stop, report):
    if not retry_motion(lambda: go_home(w.robot), f"{w.arm} short of home", stop, report):
        return False
    w.last_q[w.arm] = w.read_joints_rad(w.robot)
    return True


def resume_path(w, path):
    """Continue along the planned path from the closest point to the measured joints."""
    current = np.asarray(w.read_joints_rad(w.robot))
    path = np.asarray(path)
    if len(path) == 1:
        return [list(current), list(path[0])] if np.max(np.abs(path[0] - current)) <= math.radians(6) else None
    segment = np.diff(path, axis=0)
    length_squared = np.sum(segment**2, axis=1)
    progress = np.sum((current - path[:-1]) * segment, axis=1) / np.maximum(length_squared, 1e-12)
    projected = path[:-1] + np.clip(progress, 0., 1.)[:, None] * segment
    distance = np.max(np.abs(projected - current), axis=1)
    nearest = int(np.argmin(distance))
    if distance[nearest] > math.radians(6):
        return None
    return [list(current), list(projected[nearest]), *path[nearest+1:]]


def retry_step(w, bb, label, gripper, stop, report, *, path=None):
    path = dict(bb["plans"])[label] if path is None else path

    def resume():
        remaining = resume_path(w, path)
        if remaining is None:
            return False
        return w._follow(bb, label, gripper, path=remaining)

    return retry_motion(resume, f"{w.arm} short of {label}", stop, report)


def return_held_cube(w, bb, report, stop, *, undo=()):
    """Reverse the planned carry, then put the cube back at its pickup spot."""
    paths = dict(bb["plans"])
    for label in undo:
        if not retry_step(w, bb, label, bb["hold"], stop, report, path=paths[label][::-1]):
            return False
    lift = paths["lift"]
    if not retry_step(w, bb, "lift", bb["hold"], stop, report, path=lift[::-1]):
        return False
    if not release_cube(w, bb, stop, report):
        return False
    if not retry_step(w, bb, "lift", bb["opening"], stop, report):
        return False
    if home(w, stop, report):
        report("Cube returned; trying another pick")
    return False


def release_cube(w, bb, stop, report):
    def open_at_rest():
        joints = w.read_joints_rad(w.robot)
        return w.send_joints(w.robot, joints, gripper=bb["opening"], sag=False, gripper_tolerance=2.0)

    if not retry_motion(open_at_rest, f"{w.arm} gripper release incomplete", stop, report):
        return False
    if stop.wait(max(0., getattr(w.args, "release_pause", .2))):
        return False
    bb["released"] = True
    return True


def pick_and_stack(w, bb, report, stop):
    report("Picking " + bb["task"].shape["label"])
    if not w.grasp(bb):
        if bb.get("why", "").startswith("gripper "):
            w.back_off(bb)  # lift clear with the jaws open
        report(f"Miss: {bb.get('why', 'grasp failed')}; homing")
        home(w, stop, report)
        return False
    if not w.lift(bb) and not retry_step(w, bb, "lift", bb["hold"], stop, report):
        return False
    if w.still_holding(bb):
        report("Carrying to destination and setting down")
        bb["release_at"] = "place"
        if not w._follow(bb, "over handoff", bb["hold"]):
            report("Carry did not arrive; returning the held cube")
            return return_held_cube(w, bb, report, stop, undo=("over handoff",))
        if not w._follow(bb, "place", bb["hold"]):
            report("Descent did not arrive; returning the held cube")
            return return_held_cube(w, bb, report, stop, undo=("place", "over handoff"))
        if w.still_holding(bb):
            if not release_cube(w, bb, stop, report):
                return False
            if not retry_step(w, bb, "leave handoff", bb["opening"], stop, report):
                return False
            return home(w, stop, report)
        bb["released"] = True
        if not retry_step(w, bb, "leave handoff", bb["opening"], stop, report):
            return False
    report("Cube slipped; homing")
    home(w, stop, report)
    return False


def build(w, planner, camera, goal, workers, stop, start, status, *, before_stack=None,
          base_colour=None, peer_status=None, shared_motion=None, already_home=False, allow_base=None):
    def report(message):
        if status.get("message") != message:
            status["message"] = message
            label = w.arm.removeprefix("follower_").capitalize()
            print(f"[Game 3] {label} | {message}", flush=True)

    base_cfg = arms.base(w.arm)
    base = (base_cfg["x"], base_cfg["y"])
    other_arms = {arm: list(HOME_Q) for arm in arms.followers() if arm != w.arm}
    from games.pick_and_place_simple import small_gripper, object_gripper, taught_gripper
    small = small_gripper([w.arm]).get(w.arm, {})
    normal = object_gripper(taught_gripper()).get(w.arm)
    block_size = status["block_size"]
    motion_lock = nullcontext() if shared_motion is None else shared_motion.condition
    peer_arm = next(iter(other_arms), None)

    def yield_turn():
        if shared_motion is not None:
            with motion_lock:
                if shared_motion.next_arm == w.arm:
                    shared_motion.next_arm = None
                    motion_lock.notify_all()

    def protected_sites():
        if peer_status is None:
            return {}
        sites = dict(peer_status["sites"])
        peer_tower = peer_status["tower"]
        if peer_tower is not None:
            sites.setdefault(peer_tower, (0, 0., block_size))
        return sites
    blocks = None
    missed = []
    tried_bases = []
    reported_two = False

    while not start.wait(.1):
        if stop.is_set():
            return
    if stop.is_set():
        return
    tower = status["tower"]
    if not already_home and not home(w, stop, report):
        return
    if before_stack is not None:
        if not before_stack(report) or stop.is_set() or not home(w, stop, report):
            return
    if tower is not None:
        report(f"Edge picks to tower point TABLE {tower}")
    while not stop.is_set():
        revision = None if shared_motion is None else shared_motion.revision
        objects, bins = camera.look(require_fresh=True)
        if stop.is_set():
            return
        if objects is None:
            yield_turn()
            report("Waiting for fresh cube detections")
            stop.wait(.25)
            continue
        if shared_motion is not None and shared_motion.revision != revision:
            continue
        scene_sites = protected_sites()
        stock = [obj for obj in objects if all(
            math.dist(obj["xyz"][:2], site) > TOWER_CLEARANCE for site in scene_sites)]
        if base_colour is not None and blocks is not None and not any(
                obj.get("colour") == base_colour and obj["name"] == "cube"
                and math.dist(obj["xyz"][:2], tower) <= .018 for obj in stock):
            report("Base cube no longer confirmed; looking for a blue base again")
            blocks = None
            status["tower"] = None
            status["sites"] = {}

        if blocks is None:
            if base_colour is None:
                seed = min(stock, key=lambda obj: math.dist(obj["xyz"][:2], tower), default=None)
                if seed is not None and math.dist(seed["xyz"][:2], tower) > .018:
                    seed = None
            else:
                bases = [obj for obj in stock if obj.get("colour") == base_colour and obj["name"] == "cube"
                         and obj.get("size") in ("small", "large")
                         and w.args.min_reach <= math.dist(obj["xyz"][:2], base) <= w.args.max_reach
                         and (allow_base is None or allow_base(obj["xyz"][:2]))]
                ordered = edge_order(bases, objects, base)
                seed = next((obj for obj in ordered if all(
                    math.dist(obj["xyz"][:2], site) >= .015 for site in tried_bases)), None)
                if seed is None and ordered:
                    tried_bases.clear()
                    seed = ordered[0]
                if seed is None:
                    yield_turn()
                    report(f"Waiting for a reachable {base_colour} base cube")
                    stop.wait(.25)
                    continue
                tower = tuple(map(float, seed["xyz"][:2]))
                status["tower"] = tower
                report(f"Topping up base cube at TABLE {tower}")
            blocks = []
            if seed is not None:
                stl = object_stl(seed)
                height, side = jaw.object_height(stl), jaw.object_footprint(stl)[0]
                blocks.append((height, side))
                report(f"Starting on existing cube at nominal height {1000*height:.0f} mm")

        layers = len(blocks)
        support = sum(height for height, _ in blocks)
        width = max((side for _, side in blocks), default=block_size)
        status["sites"] = {tower: (layers, support, width)} if layers else {}
        if layers >= goal:
            report(f"Placed {layers}/{goal} layers at nominal height {1000*support:.0f} mm")
            return
        if layers >= 2 and not reported_two:
            report(f"Two layers placed; continuing to {goal}")
            reported_two = True

        outline = None
        if layers:
            half = width / math.sqrt(2)
            corners = [[tower[0]+dx, tower[1]+dy, z, 1.] for z in (0., support)
                       for dx in (-half, half) for dy in (-half, half)]
            to_robot = np.linalg.inv(camera.table_from_default)
            robot_xyz = (np.asarray(corners) @ to_robot.T)[:, :3]
            outline = cv2.convexHull(camera.vision.cam.project(robot_xyz).astype(np.float32))
        cubes = candidates(stock, tower, base, w.args.max_reach, layers, (), outline)
        cubes = [obj for obj in cubes if math.dist(obj["xyz"][:2], base) >= w.args.min_reach]
        tasks = []
        for obj in edge_order(cubes, objects, base):
            mark = cube_mark(w.arm, obj, small, normal, w.args.grip_margin)
            mark.update(tower_support=support, handoff_to=tower)
            if scene_sites:
                mark["other_towers"] = [(site, top, side) for site, (_, top, side) in scene_sites.items() if top > 0]
            tasks.append(Task(len(tasks)+1, TO_HANDOFF, w.arm, mark, {"xyz": [*tower, support], "colour": "tower"}))
        if not tasks:
            yield_turn()
            if base_colour is not None:
                tried_bases.append(tower)
                blocks = None
                status["tower"] = None
                status["sites"] = {}
            report(f"No reachable edge picks for layer {layers+1}/{goal}; rescanning")
            stop.wait(.25)
            continue
        report(f"Layer {layers+1}/{goal}: planning edge picks from {len(tasks)} reachable cubes")
        obstacles = {"shapes": [], "boxes": bins, "arms": other_arms}
        bb = plan_in_pick_order(planner, tasks, w.read_joints_rad(w.robot), obstacles,
                                w.args, workers, stop, missed)
        if stop.is_set():
            return
        if bb is None:
            yield_turn()
            if base_colour is not None:
                tried_bases.append(tower)
                blocks = None
                status["tower"] = None
                status["sites"] = {}
            report("No usable edge pick; rescanning")
            stop.wait(.25)
            continue
        target = bb["task"].shape
        with motion_lock:
            if shared_motion is not None:
                while (not stop.is_set() and shared_motion.revision == revision
                       and shared_motion.next_arm == peer_arm and not peer_status.get("finished")):
                    motion_lock.wait(.1)
                if shared_motion.revision != revision or protected_sites() != scene_sites:
                    report("Scene changed while planning; taking a fresh look")
                    continue
            if stop.is_set():
                return
            report(f"Selected {target['label']} at TABLE {target['xyz'][:2]}")
            status["motion"] = bb["plans"]
            try:
                if stop.wait(.12):
                    return
                success = pick_and_stack(w, bb, report, stop)
            finally:
                status.pop("motion", None)
                if shared_motion is not None:
                    shared_motion.revision += 1
                    shared_motion.next_arm = None if peer_status.get("finished") else peer_arm
                    motion_lock.notify_all()
            if success:
                height = jaw.object_height(object_stl(target))
                blocks.append((height, target["cube_side"]))
                final_height = support + height
                status["sites"] = {tower: (len(blocks), final_height, max(width, target["cube_side"]))}
                if len(blocks) == goal:
                    report(f"Placed {goal}/{goal} layers at nominal height {1000*final_height:.0f} mm")
                    return
            else:
                report(f"{target['label']}: moved to the end of the pick queue; retrying layer {layers+1}/{goal}")
        record_pick(missed, target, success)
