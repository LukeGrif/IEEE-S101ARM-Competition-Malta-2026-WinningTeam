"""Planning a pick and place for one arm: every waypoint's pose (M-FRPSO IK) and the collision-free path to it
(RRT-Connect), in the planning world of planning/sim.py (the table, the bins, the other objects and the other arm as
obstacles).

    plans, grasp_z = plan_task(task, start_q, obstacles, args)          # [(label, joint path)], grasp height
    plans = plan_sequence(world, start_q, [("above", xyz), ("grasp", xyz)], seed)

`args` holds the tuning values (the games' command line options: --approach, --lift, --clearance, ...).
PyBullet is used by one thread at a time: hold PLAN_LOCK around plan_task when arms plan in parallel.
"""
import math
import re
import threading
import time

import numpy as np

from core import arms as arm_config
from core.arms import arm_from_table
from hardware.gripper import GRIPPER_OPEN, command_for_tip_gap, open_command
from planning.footprints import footprint, object_stl
from planning.sim import JOINTS, START_Q, URDF_FILE, World
from perception.detection import bin_size
from state_machine.coordinator import TO_HANDOFF, bin_drop, bin_room, bins_from_args, reach

HOME_Q = list(START_Q)                    # the home pose, radians (config/arms.yaml home)
SHAPE_RADIUS = 0.03      # other marked shapes are obstacles: a column of this radius up to their top [m]
PLAN_LOCK = threading.Lock()   # PyBullet is used by one thread at a time

PRECISE = 0.012        # m: how close the grasp must be at most
GRASP_TIGHT = 0.005    # m: the grasp is first tried this close (one start), PRECISE only when that fails: a top-down
                       # pose far out often settles short along the reach, which a 12 mm allowance hid
ROUGH = 0.03           # m: the in-between points (above, lift, over the box) only need to be about right
SEED_TRIES = 3         # a failed point is tried again from other random starts


class PlanTimeout(RuntimeError):
    """plan_task ran past its time (args.plan_timeout): it stops by itself between two IK / path searches. progress:
    the grasp options already tried (and failed) for this object, {"tried": {option: (reach miss, stop the heights)},
    "error": the last failure}; given back as task.shape["plan_progress"], the next plan of the object goes on after
    them instead of from scratch. log: the planner's printout (planning/planner_service.py)."""

    def __init__(self, message, progress=None, log=""):
        super().__init__(message)
        self.progress = progress if progress is not None else {"tried": {}, "error": None}
        self.log = log

    def __reduce__(self):                      # so it crosses from the planner's process with its progress
        return PlanTimeout, (str(self), self.progress, self.log)


def _check_time(world):
    """Raise PlanTimeout once the world's plan_task deadline (time.monotonic) has passed."""
    deadline = getattr(world, "deadline", None)
    if deadline is not None and time.monotonic() > deadline:
        raise PlanTimeout("out of time")


def plan_sequence(world, start_q, waypoints, seed, postures=None, seed_tries=None, on_reached=None,
                  grasp_tolerance=None, touch_table=None, touch_whole_arm=False, touch_objects=None,
                  straight_grasp=False, straight_sweep=False):
    """Plan start -> each waypoint in turn. waypoints: [(label, xyz in the arm frame)] or
    [(label, xyz, tolerance m)]; without a tolerance the grasp is PRECISE and every other point ROUGH.
    grasp_tolerance (--grasp-tolerance, m): the most the grasp may be off instead of PRECISE (12 mm); the planned
    grasp point (forward kinematics of the joint angles found) farther than that from the object: no plan.
    postures: {label: [gripper postures to try, in order]} ("horizontal", "down", "free"; planning.sim.World.find_pose),
    seed_tries: random starts per point (default SEED_TRIES); a failed start costs ~1.5 s, a pose that exists
    is found in ~10 ms.
    default horizontal. touch_table: {label: depth [m]}: for these steps (their pose and the path to it) the
    gripper may touch the table, down to that depth (World.touch_table; touch_whole_arm: every link of the arm
    may touch it). touch_objects: (labels, bodies): for these steps (their pose and the path to it) the fingers are
    not checked against those bodies (World.touch_objects: a neighbour pushed aside).
    Returns [(label, path)] or raises
    RuntimeError naming the step that failed."""
    q = np.array(start_q, float)
    q[4] = world.start_q[4]          # wrist roll is fixed at its value when the world was built
    plans = []
    for waypoint in waypoints:
        label, xyz = waypoint[:2]
        if len(waypoint) > 2:                   # its own tolerance, or tolerances to try in turn
            tolerances = list(waypoint[2]) if isinstance(waypoint[2], (list, tuple)) else [waypoint[2]]
        else:   # aim precisely; only the in-between points fall back to ROUGH when that fails
            if label == "grasp":
                loosest = PRECISE if grasp_tolerance is None else float(grasp_tolerance)
                tolerances = [min(GRASP_TIGHT, loosest), loosest] if loosest > GRASP_TIGHT else [loosest]
            else:
                tolerances = [PRECISE, ROUGH]
        world.start_q = q.tolist()
        result = None
        world.touch_table((touch_table or {}).get(label), whole_arm=touch_whole_arm)
        world.touch_objects(touch_objects[1] if touch_objects and label in touch_objects[0] else ())
        print(f"    planning '{label}' ...", flush=True)
        for posture in (postures or {}).get(label, ["horizontal"]):
            for tolerance in tolerances:
                tries = SEED_TRIES if seed_tries is None else seed_tries
                if label == "grasp" and tolerance == GRASP_TIGHT and len(tolerances) > 1:
                    tries = 1                   # one quick try at the tight one; a failed start costs ~1.5 s
                for attempt in range(tries):
                    _check_time(world)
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
            print(f"    planned grasp: {1000 * np.linalg.norm(off):.0f} mm from the requested TCP target "
                  f"({abs(along):.0f} mm {'beyond' if along > 0 else 'short'} along the reach, {abs(across):.0f} mm "
                  f"{'left' if across > 0 else 'right'}, {1000 * off[2]:+.0f} mm in height)")
        _check_time(world)
        if (straight_grasp and label == "grasp") or (straight_sweep and label != "above sweep"):
            mode = world.path_mode
            world.path_mode = "direct"
            try:
                path = straight_line(world, q, result.joint_positions, posture, seed, tolerance=.003)
            finally:
                world.path_mode = mode
            if path is None:
                raise RuntimeError(f"no straight path for {label}")
        elif getattr(world, "path_mode", "rrt") == "direct":
            route = direct_route(world, q, result.joint_positions, posture, seed)
            world.start_q = q.tolist()
            path = None if route is None else route.path
        else:
            route = world.find_path(result.joint_positions, seed)
            path = None if route is None else route.path
        if path is None:
            raise RuntimeError(f"no collision-free path to '{label}'")
        plans.append((label, path))
        q = np.asarray(path[-1], float)
        if on_reached is not None:
            on_reached(label, q)                 # e.g. from the grasp on, the gripper holds the object
    world.touch_table(None)
    world.touch_objects()
    return plans


TRAVEL_HEIGHT = 0.20   # m above the table: where a blocked move goes over the top (path "direct")
TRAVEL_STEP = 0.03     # m: lower travel heights tried, down to just above the move's higher end
LINE_STEP = 0.02       # m: a straight line in space is followed through an IK pose every this far
LINE_JUMP = math.radians(30.0)   # most any joint may turn between two of those poses (more: another IK branch)


def straight_line(world, q_from, q_to, posture, seed, _upward=False, *, tolerance=PRECISE):
    """The gripper on a STRAIGHT LINE in space from where it is at q_from to where it is at q_to (straight down
    onto the object, straight up, across): an IK pose every LINE_STEP along it (in `posture`), the moves between them
    checked for collisions (World.find_path, path "direct": only the straight joint move); no IK pose on the line,
    a joint turning more than LINE_JUMP between two of them, or a blocked move: None. A straight move in joint space is
    not one in space: from above the object down to the grasp the shoulder turns ~50 deg and the gripper swings out
    in an arc, into the neighbours. [joint path] or None."""
    world.show(q_from)
    a = world.tcp()
    world.show(q_to)
    b = world.tcp()
    if b[2] < a[2] - 1e-3 and not _upward:
        # going down (onto the object, into the bin): built up from the LOW end, so the poses near the objects have
        # the low end's wrist tilt and any change of tilt happens up high, where there is room (built from the top,
        # the last 2 cm into the grasp turned the shoulder ~30 deg, the open jaws sweeping into a neighbour)
        path = straight_line(world, q_to, q_from, posture, seed, _upward=True, tolerance=tolerance)
        return None if path is None else path[::-1]
    n = int(math.ceil(float(np.linalg.norm(b - a)) / LINE_STEP))
    path, prev = [list(q_from)], list(q_from)
    for i in range(1, n + 1):
        if i < n:
            # seeded from the blend of the two ends: the IK pose closest to it, so the wrist goes smoothly from its
            # angle at the start to its angle at the end (seeded from the pose before, the grasp's own pose came
            # up to ~70 deg away at the last step)
            world.start_q = list(np.asarray(q_from, float) + (np.asarray(q_to, float) - np.asarray(q_from, float)) * i / n)
            found = world.find_pose(a + (b - a) * i / n, seed, tolerance=tolerance, posture=posture)
            if found is None or not found.success:
                return None
            nxt = list(found.joint_positions)
        else:
            nxt = list(q_to)
        if np.max(np.abs(np.asarray(nxt) - np.asarray(prev))) > LINE_JUMP:
            return None
        world.start_q = prev
        route = world.find_path(nxt, seed)
        if route is None:
            return None
        path.append(nxt)
        prev = nxt
    return path


def direct_route(world, q_from, q_to, posture, seed):
    """Path "direct" (no RRT-Connect search): q_from -> q_to as 1. a straight line in space (straight_line), 2. else
    the straight joint-space move, 3. else over the top: straight UP from where the gripper is, ACROSS at a travel
    height and straight DOWN onto q_to (each leg 1. or 2.). The travel height: world.travel_height (TRAVEL_HEIGHT),
    lower in TRAVEL_STEP steps where the arm does not reach it, down to just above the move's higher end; without a
    pose straight up from the start (e.g. home, close to the base): across and down only. Every move checked for
    collisions, the held object included. RRTConnectResult or None."""
    from planning.rrt_connect import RRTConnectResult

    def leg(q1, q2):
        path = straight_line(world, q1, q2, posture, seed)
        if path is None:
            world.start_q = list(q1)
            route = world.find_path(q2, seed)
            path = None if route is None else [list(x) for x in route.path]
        return path

    _check_time(world)
    path = leg(q_from, q_to)
    if path is not None:
        return RRTConnectResult(path=path, iterations=0)
    world.show(q_from)
    a = world.tcp()
    world.show(q_to)
    b = world.tcp()
    top = float(max(a[2], b[2]))
    high = float(getattr(world, "travel_height", None) or TRAVEL_HEIGHT)
    heights = [h for h in np.arange(high, top + 0.02, -TRAVEL_STEP)] or [top + 0.03]

    def pose(xy, h, near):
        world.start_q = list(near)
        found = world.find_pose([xy[0], xy[1], h], seed, tolerance=ROUGH, posture=posture)
        return None if found is None or not found.success else list(found.joint_positions)

    for h in heights:
        _check_time(world)
        over = pose(b, h, q_to)                    # above the goal: straight down onto it
        if over is None:
            continue
        up = pose(a, h, q_from)                    # above the start: straight up from it
        for vias in ([up, over], [over]) if up is not None else ([over],):
            points = [list(q_from), *vias, list(q_to)]
            path = [list(q_from)]
            for q1, q2 in zip(points[:-1], points[1:]):
                part = leg(q1, q2)
                if part is None:
                    break
                path += part[1:]
            else:
                print(f"    blocked: over the top at {100 * h:.0f} cm", flush=True)
                return RRTConnectResult(path=path, iterations=0)
    return None


# ---------------------------------------------------------------------------------------------- the planning world
def add_obstacle(world, x, y, half_x, half_y, height, yaw=0.0):
    """A box from the table up to `height` at (x, y) in the arm frame, turned by yaw [rad] about z, as an obstacle for
    the planners."""
    import pybullet as p

    c = world.client
    half = [half_x, half_y, height / 2]
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=c)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0.6, 0.4, 0.2, 0.5], physicsClientId=c)
    body = p.createMultiBody(0, col, vis, basePosition=[x, y, height / 2],
                             baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, float(yaw)]), physicsClientId=c)
    world.checker.obstacle_body_ids.append(body)
    world.checker.invalidate_aabbs()                       # the collision check's cached boxes (planning/ik.py)
    getattr(world, "extra_bodies", []).append(body)        # removed by the world's next reset()
    return body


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
    world.checker.invalidate_aabbs()
    getattr(world, "extra_bodies", []).append(body)
    return body


def add_prism(world, polygon, height):
    """A prism from the table up to `height` over a convex outline (corners xy, arm frame: an object next to the one
    being picked, its real footprint turned as the camera sees it), as an obstacle for the planners."""
    import pybullet as p

    c = world.client
    polygon = np.asarray(polygon, float)
    centre = polygon.mean(axis=0)
    corners = [[float(x - centre[0]), float(y - centre[1]), z] for z in (-height / 2, height / 2) for x, y in polygon]
    col = p.createCollisionShape(p.GEOM_MESH, vertices=corners, physicsClientId=c)     # their convex hull
    body = p.createMultiBody(0, col, basePosition=[centre[0], centre[1], height / 2], physicsClientId=c)
    world.checker.obstacle_body_ids.append(body)
    world.checker.invalidate_aabbs()
    getattr(world, "extra_bodies", []).append(body)
    return body


def remove_bodies(world, bodies):
    """Take obstacles added for this plan (add_column, add_prism, add_obstacle) out of the planning world again."""
    import pybullet as p

    for body in bodies:
        world.checker.obstacle_body_ids.remove(body)
        world.extra_bodies.remove(body)
        p.removeBody(body, physicsClientId=world.client)
    world.checker.invalidate_aabbs()


MIN_CORE = 0.003          # [m] a neighbour's core (neighbour_cores) is never thinner than this from its centre


def neighbour_cores(world, placed, args, depth):
    """For the fingers when they may push a neighbour (args.contact_depths): each other object again, as what the
    fingers must still stay out of: its REAL outline (no --neighbour-margin) less `depth` [m] all round, and less the
    collision check's own margin (so the check, which keeps that margin from every body, lets a finger exactly
    `depth` past where the object's side really is: 0 = up to touching it). It reaches from the table to the
    object's top: a finger coming down ON a neighbour, farther in than `depth` from its side, has no plan. placed:
    [(mark, xy, height)] of the neighbours. Returns the bodies (remove_bodies)."""
    inside = float(depth) + world.checker.collision_margin_m
    bodies = []
    for mark, xy, height in placed:
        radius = getattr(args, "neighbour_radius", -1.0)
        if radius > 0:
            bodies.append(add_column(world, *xy, max(radius - inside, MIN_CORE), height))
            continue
        fp = footprint(mark, xy, math.degrees(math.atan2(arm_from_table(world.arm)[1, 0],
                                                         arm_from_table(world.arm)[0, 0])),
                       0.0, getattr(args, "neighbour_shape", None) or "column")
        if fp.polygon is None:
            bodies.append(add_column(world, *xy, max(fp.radius - inside, MIN_CORE), height))
        else:
            centre = np.asarray(xy, float)
            apothem = float(fp.distance(centre)) * -1.0                  # its centre to its nearest side
            scale = max(apothem - inside, MIN_CORE) / apothem
            bodies.append(add_prism(world, centre + (fp.polygon - centre) * scale, height))
    return bodies


def neighbour_footprint(mark, xy, args, turn_deg=0.0):
    """Another object standing at xy (arm frame) as what the gripper must keep out of (planning/footprints.py
    Footprint), or None when the other objects are not obstacles (--neighbour-radius 0). --neighbour-radius < 0
    (default): the object's own size + --neighbour-margin: its real outline turned by the camera's angle of it where
    that is known (args.neighbour_shape "footprint", config/games/pick_and_place_simple.yaml: a cube's four faces,
    the pentagonal prism's five), else a circle of its widest half width (any orientation; args.neighbour_shape
    "column": always). > 0: a circle of that radius for every object. turn_deg: TABLE -> the arm's frame."""
    radius = getattr(args, "neighbour_radius", -1.0)
    if radius == 0:
        return None
    if radius > 0:
        return footprint(mark, xy, radius=radius)
    return footprint(mark, xy, turn_deg, getattr(args, "neighbour_margin", 0.005),
                     getattr(args, "neighbour_shape", None) or "column")


# ---------------------------------------------------------------------------------------------- wrist roll (top-down)
# For a top-down grasp the wrist roll turns the jaws about the vertical: at roll r (deg) they close along a line
# about r deg from the reach (measured in the planning world: -90 = across the reach, the home pose's roll; 0 =
# along it, the fixed finger on the base's side). The planner tries the rolls whose fingers come down in free space.
DOWN_REACH = 0.34         # beyond this from the base a top-down grasp may simply be out of reach (it ends ~35 cm)
DOWN_ROLLS_DEG = (0, -90, 90, -45, 45, -135, 135)   # preference when nothing is near: 0 first (an arm stopping short
                                                    # of the object still closes on it), then the old -90
FIXED_FACE = 0.030        # the fixed finger's inner face from the grasp point, along the jaws' closing line [m]
FINGER_THICK = 0.008      # finger plate thickness [m]
FINGER_HALF_WIDTH = 0.012  # half the finger plates' width, across the closing line [m]
MOVING_HALF_WIDTH = 0.014  # the same for the moving finger: the Game 1 finger's blade is 28 mm wide
                           # (models/robot/so101/assets/moving_jaw_game1.stl; the stock one tapered to ~11 mm)


def finger_points(xy, roll_deg, opening_cmd):
    """Points on the two fingers (arm frame xy) for a top-down grasp at xy with that wrist roll and jaw opening."""
    from hardware.gripper import opening_width

    reach = math.atan2(xy[1], xy[0])
    axis = np.array([math.cos(reach + math.radians(roll_deg)), math.sin(reach + math.radians(roll_deg))])
    side = np.array([-axis[1], axis[0]])
    fixed = np.asarray(xy) - axis * (FIXED_FACE + FINGER_THICK / 2)
    moving = np.asarray(xy) + axis * (opening_width(opening_cmd) / 2 + FINGER_THICK / 2)
    return ([fixed + side * k * FINGER_HALF_WIDTH for k in (-1.0, 0.0, 1.0)]
            + [moving + side * k * MOVING_HALF_WIDTH for k in (-1.0, 0.0, 1.0)])


def finger_clearance(points, neighbours, boxes, box_half):
    """The least room [m] between the finger points and the other objects (planning/footprints.py Footprint: a
    circle or the object's outline) and the bin walls:
    each box an (xy, yaw rad, half_x, half_y) rectangle (the bin's STL size, turned), or a plain xy (a square of half
    side box_half); negative: a finger would land on something."""
    best = math.inf
    for point in points:
        for other in neighbours:
            best = min(best, other.distance(point) - FINGER_THICK / 2)
        for box in boxes:
            if isinstance(box, tuple) and len(box) == 4:
                centre, yaw, half_x, half_y = box
                c, s_ = math.cos(yaw), math.sin(yaw)
                rel = np.asarray(point, float) - np.asarray(centre, float)
                d = np.abs(np.array([c * rel[0] + s_ * rel[1], -s_ * rel[0] + c * rel[1]]))
                half = np.array([half_x, half_y])
            else:
                d, half = np.abs(point - box), np.array([box_half, box_half])
            inside = bool(np.all(d < half))
            to_wall = float(np.min(half - d)) if inside else float(np.linalg.norm(np.maximum(d - half, 0.0)))
            best = min(best, to_wall - FINGER_THICK / 2)
    return best


def _wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


FACE_ROLL_TOL = 5.0      # [deg] fixed_finger_on_face: a wrist roll is kept only with the jaws this close to a face's normal


def face_roll(world, start_q, xy, roll_deg, axis_deg, z=0.05, rounds=2):
    """The wrist roll [deg] whose top-down pose at xy really points the jaws (fixed finger -> moving) at axis_deg (arm
    frame): the pose found for a roll may tilt the gripper (down: within 30 deg), which turns the jaws up to ~15 deg
    off reach + roll; each round measures that and turns the roll back by it. Returns (roll, how far the jaws still
    are from axis_deg) [deg]; (roll_deg, None) when no pose is found."""
    low, high = world.roll_limits()
    roll, off = roll_deg, None
    try:
        for _ in range(rounds):
            q = list(start_q)
            q[4] = math.radians(roll)
            world.set_start(q)
            pose = world.find_pose([xy[0], xy[1], z], 0, tolerance=ROUGH, posture="down")
            if pose is None or not pose.success:
                break
            axis = world.jaw_axis(pose.joint_positions)
            off = _wrap(math.degrees(math.atan2(axis[1], axis[0])) - axis_deg)
            if abs(off) < 0.5 or not low <= math.radians(roll - off) <= high:
                break
            roll, off = roll - off, None                       # measured again in the next round
    finally:
        world.set_start(start_q)
    return round(roll, 1), off


def down_rolls(world, start_q, xy, opening_cmd, neighbours, boxes, args, faces=None, yaw=None, room_to_turn=True,
               fixed_on_face=False):
    """The wrist rolls [rad] to try for a top-down grasp at xy, best first: those whose fingers have
    --finger-clearance of room in --down-roll's preference order, then the rest by room. --down-roll across: the
    start pose's roll only (the old behaviour).
    faces / yaw: an object with parallel faces every `faces` deg (a cube: 90) and its angle seen from the camera
    (deg, arm frame): the jaws close square to a pair of faces (a corner grip makes it twist in the jaws); a roll
    off the faces is only tried when it has room to turn into the jaws (room_to_turn). Without a yaw, any roll.
    fixed_on_face (config/grasping.yaml fixed_finger_on_face; a pentagonal prism, faces 72): yaw is one face's OUTWARD
    normal, and the FIXED finger lies flat on a face (the moving one closes on the corner opposite it): the jaws point
    from that face into the object, one roll per face (the least wrist turn first), each corrected to what the pose
    really gives (face_roll)."""
    if getattr(args, "down_roll", "auto") == "across":
        return [float(start_q[4])]
    low, high = world.roll_limits()
    need = getattr(args, "finger_clearance", 0.006)
    candidates = list(DOWN_ROLLS_DEG)
    if faces and yaw is not None and fixed_on_face:
        reach = math.degrees(math.atan2(xy[1], xy[0]))
        axes = [_wrap(yaw + k * faces + 180.0) for k in range(int(round(360 / faces)))]   # fixed finger -> moving
        rolls = [(round(_wrap(a - reach), 1), a) for a in axes]
        rolls = [(r, a) for r, a in rolls if low <= math.radians(r) <= high]
        rolls.sort(key=lambda ra: abs(_wrap(math.degrees(float(start_q[4])) - ra[0])))   # the least wrist turn first
        fitted = [face_roll(world, start_q, xy, r, a) for r, a in rolls]
        # a roll whose jaws stay more than FACE_ROLL_TOL off the face (the correction hit the roll's limit) is dropped
        square = [r for r, off in fitted if off is None or abs(off) <= FACE_ROLL_TOL] or [r for r, _ in fitted]
        candidates = square + ([r for r in DOWN_ROLLS_DEG if all(abs(_wrap(r - s)) > 10 for s in square)]
                               if room_to_turn else [])
    elif faces and yaw is not None:
        reach = math.degrees(math.atan2(xy[1], xy[0]))
        square = sorted({round(_wrap(yaw + k * faces - reach), 1) for k in range(int(round(360 / faces)))},
                        key=lambda r: (min(abs(r), abs(_wrap(r - 180))) > 45, abs(r)))   # nearest along the reach first
        candidates = square + ([r for r in DOWN_ROLLS_DEG if all(abs(_wrap(r - a)) > 10 for a in square)]
                               if room_to_turn else [])
    scored = []
    for rank, roll in enumerate(candidates):
        if not low <= math.radians(roll) <= high:
            continue
        room = finger_clearance(finger_points(xy, roll, opening_cmd), neighbours, boxes,
                                max(bin_size(getattr(args, "box_size", None))[:2]))
        scored.append((room < need, rank if room >= need else -room, roll, room))
    scored.sort()
    return [math.radians(roll) for _, _, roll, _ in scored[:max(1, getattr(args, "down_rolls", 3))]]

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
    world.checker.invalidate_aabbs()                       # it moved: the collision check's cached boxes
    return body


def fixed_finger_shift(half_width, args):
    """How far [m] the grasp point goes from the object's centre towards the fixed finger (so the object sits
    nearer the wide-open moving finger) for an object `half_width` wide each side: half its width plus
    args.fixed_finger_clearance minus the fixed finger's distance from the grasp point (hardware/gripper.py
    jaw_table: 29.9 mm); 0 when that is negative or the clearance is not set (the other games)."""
    clearance = getattr(args, "fixed_finger_clearance", None)
    if not clearance:
        return 0.0
    from hardware.gripper import jaw_table

    info = jaw_table()[2]
    fixed = float(info["grasp_x"] - info["fixed_face_x"])
    return max(0.0, float(half_width) + float(clearance) - fixed)


def grasp_height(top, args):
    """Height of the point between the jaws at the grasp: half the object's height (--grasp-at middle, the default)
    or --grasp-depth below its top (--grasp-at top); never below --min-grasp-z (the lowest the jaws reach). If
    there is no pose there, the planner tries 5 mm higher each time."""
    z = top / 2 if getattr(args, "grasp_at", "middle") == "middle" else top - args.grasp_depth
    return max(z, args.min_grasp_z)


# How far the fingers reach below the grasp point when the gripper is level (PyBullet, models/robot/so101: plates from
# 3.3 cm below to 2.9 cm above it). A level grasp point cannot go lower than about 3.5 cm (table clearance).
LEVEL_JAW_BELOW = 0.033


GRASP_DEFAULTS = {"postures": "auto", "min_finger_cover": 0.012, "squeeze": 2.0, "faces": None,
                  "fixed_finger_on_face": False,
                  "level_over_top": True, "drop_posture": "level", "level_jaws_at_drop": True}
LEVEL_JAWS_TOL_DEG = 3.0                  # a wrist roll this close to level jaws counts as level


def level_roll(roll, limits=None):
    """The wrist roll nearest `roll` that puts the jaws as at the start: the home roll (config/arms.yaml, -90 deg:
    the two jaws side by side, level with the table) or that turned 180 deg (the same jaws, swapped sides); within
    `limits` (low, high) [rad] when given. None when neither is within the limits."""
    home = float(HOME_Q[4])
    candidates = [home + k * math.pi for k in (-2, -1, 0, 1, 2)]
    if limits is not None:
        candidates = [c for c in candidates if limits[0] - 1e-6 <= c <= limits[1] + 1e-6]
    return min(candidates, key=lambda c: abs(c - roll)) if candidates else None


def jaws_level(q) -> bool:
    """Whether the wrist roll of joints q has the jaws as at the start (level_roll), within LEVEL_JAWS_TOL_DEG."""
    return abs(math.degrees(level_roll(float(q[4])) - float(q[4]))) <= LEVEL_JAWS_TOL_DEG


def grasp_settings(name, size=None):
    """How the gripper takes this kind of object (config/grasping.yaml): postures, min_finger_cover, squeeze. A
    size ("small" / "large") also takes objects' <name>_<size> entry, on top of <name>'s (e.g. cube_small)."""
    from core import config
    from core.paths import GRASPING_FILE

    data = config.load(GRASPING_FILE, {}, required=False) or {}
    settings = dict(GRASP_DEFAULTS)
    settings.update(data.get("defaults") or {})
    settings.update((data.get("objects") or {}).get(name or "", {}) or {})
    if size:
        settings.update((data.get("objects") or {}).get(f"{name}_{size}", {}) or {})
    return settings


def opening_for_posture(arm, settings, opening, posture, *, extra_side_mm=0.0):
    """Apply the configured and task-specific fingertip clearance for a sideways grasp."""
    if posture not in ("horizontal", "level") or opening is None:
        return opening
    extra = float((settings or {}).get("level_open_extra_mm") or 0.0) + extra_side_mm
    if not extra:
        return opening

    from hardware.gripper import model_tip_gap, model_tip_table, real_tip_gap

    gap = real_tip_gap(arm, opening)
    if gap is not None:
        wider = command_for_tip_gap(arm, gap + extra / 1000.0)
        return opening if wider is None else max(float(opening), round(wider, 1))
    if not extra_side_mm:
        return opening

    # Use the model's real joint range when caliper measurements are unavailable.
    angles, gaps, (low, high) = model_tip_table()
    current_angle = low + float(opening) / 100.0 * (high - low)
    target_gap = model_tip_gap(current_angle) + extra_side_mm / 1000.0
    wider_angle = np.interp(target_gap, gaps, angles)
    return max(float(opening), 100.0 * (wider_angle - low) / (high - low))


def grasp_heights(top, posture, args, settings=None, over_top=False):
    """The heights to try for the grasp point, lowest first (5 mm steps); the planner's table clearance check
    decides which are possible.
      level (horizontal): the jaws are at that height, so from half the object's height (--grasp-at) up to
          --level-below-top under its top (higher, they close over it); not below --min-grasp-z. With
          --pick-posture level, up to where the fingers still cover --level-min-contact of the object.
      down: the fingertips hang tip_below_grasp() (from the URDF) below the grasp point, so it never goes lower than
          that + 1.2 cm (the tips 1.2 cm over the table), and at most so high that the fingers still cover the
          object's min_finger_cover (config/grasping.yaml; 1.2 cm by default, 3 cm for cylinders)."""
    from hardware.gripper import tip_below_grasp

    if posture == "down":
        low = max(grasp_height(top, args), tip_below_grasp() + 0.012)
        cover = float((settings or GRASP_DEFAULTS).get("min_finger_cover", 0.012))
        high = top + tip_below_grasp() - cover
    else:
        low, high = grasp_height(top, args), top - args.level_below_top
        # Never below where the level fingers still clear the table (--clearance): a lower target is unreachable, and
        # the IK would then stop at the nearest reachable pose up to PRECISE (12 mm) away, partly sideways, so the
        # jaws ended off-centre on small objects. Starting at the real lowest height keeps the error near zero.
        low = max(low, getattr(args, "clearance", 0.01) + LEVEL_JAW_BELOW + 0.002)
        if over_top or getattr(args, "pick_posture", "auto") == "level":
            # The level fingers are tall plates reaching LEVEL_JAW_BELOW under the grasp point, so a short object is
            # still between them with the grasp point above its top: allow that while they cover
            # --level-min-contact of it (the table clearance check decides the lowest possible height).
            high = max(high, top + LEVEL_JAW_BELOW - getattr(args, "level_min_contact", 0.015))
    if high < low - 1e-6:
        return np.array([])
    return np.arange(low, max(high, low) + 1e-6, 0.005)


def postures_for(xy_arm, args):
    """The gripper postures to try for a pick at this point (arm frame).
    --pick-posture level (default): only level (fingers parallel to the table, within --level-tolerance); an object
        too close to the base for a level gripper (about 20 cm) then has no plan instead of a top-down grasp.
    --pick-posture auto: level (straight in) first, unless it is within --close-radius of the base (a level gripper
        cannot get that close): top-down first there. The other one when the first has no pose."""
    if getattr(args, "pick_posture", "auto") == "level":
        return ["horizontal"]
    close = np.hypot(xy_arm[0], xy_arm[1]) < args.close_radius
    return ["down", "horizontal"] if close else ["horizontal", "down"]


def miss_position(shape, args):
    """The gripper command (0-100) below which closing on this object without a current rise means a miss: where the
    jaws squeeze it against the fixed finger (its narrow side, for its detected size) minus --miss-margin. None: close
    fully (--miss-margin < 0 or the shape is unknown). (It used to be where the jaw first touches an object centred on
    the grasp point; the jaw then still has to push it ~10-15 mm onto the fixed finger before the current rises, so
    objects under ~40 mm were declared missed while being picked.)"""
    if getattr(args, "miss_margin", 10.0) < 0:
        return None
    from hardware import gripper as jaw
    from perception.detection import OBJECT_SIZES, OBJECT_STL_FILES

    name = shape.get("name")
    stl = OBJECT_SIZES.get(name, {}).get(shape.get("size", "")) or OBJECT_STL_FILES.get(name)
    if stl is None:
        return None
    squeeze = jaw.squeeze_command(jaw.object_footprint(stl)[0])
    return max(0.0, squeeze - args.miss_margin)


_WORLDS = {}       # (arm, clearance) -> the arm's planning world, reused for every plan (World.reset)


def planning_world(arm, start_q, args, gripper_open=None):
    """The arm's planning world, ready for a plan from start_q: built the first time, reset afterwards (the same
    as a new one, without the ~0.85 s it takes to build). With args.gui a new world is opened each time (shown)."""
    if args.gui:
        return World([], start_q, gui=True, clearance=args.clearance, arm=arm,
                     calibration_path=arm_config.follower_calibration(arm), gripper_open=gripper_open)
    key = (arm, round(float(args.clearance), 6))
    world = _WORLDS.get(key)
    if world is None:
        world = _WORLDS[key] = World([], start_q, gui=False, clearance=args.clearance, arm=arm,
                                     calibration_path=arm_config.follower_calibration(arm), gripper_open=gripper_open)
    else:
        world.reset(start_q, gripper_open)
    world.ik_method = getattr(args, "ik", None) or "numeric"     # the simple tree: "analytic" (planning/analytic_ik)
    world.path_mode = getattr(args, "path", None) or "rrt"       # the simple tree: "direct" (no RRT-Connect search)
    world.travel_height = getattr(args, "travel_height", None)   # path "direct": over the top at this height [m]
    return world


def side_rolls(arm, start_q, args, limits):
    """The wrist rolls [rad] to try for a level (side) grasp, best first: the start pose's roll (as before), or with
    args.side_roll_outward (the simple game) the roll that puts the MOVING finger on the arm's outer side first (the
    left arm, pink at +y: +90 deg, the moving finger on its left; the right arm, blue: -90 deg, on its right; checked
    in the model: -90 puts it on the arm's right), then the other one (no plan with the first)."""
    if not getattr(args, "side_roll_outward", False):
        return [float(start_q[4])]
    outward = 1.0 if float(arm_config.base(arm)["y"]) >= 0.0 else -1.0
    first = math.radians(90.0 * outward)
    rolls = [r for r in (first, -first) if limits[0] - 1e-6 <= r <= limits[1] + 1e-6]
    return rolls or [float(start_q[4])]


def with_level_jaws(world, plans, arm, drop_posture="horizontal", seed=0, pick_posture="horizontal",
                    while_moving=False):
    """The jaws are ALWAYS as at the start (level_roll) when the object is released over the bin
    (config/grasping.yaml level_jaws_at_drop):
      1. already so over the bin: nothing to add;
      while_moving (--turn-while-moving): first the wrist turns level WHILE the arm carries the object to the bin
         (the "over box" path, World.blend_roll), no turn of its own; when that is not collision-free, 2. and 3.;
      2. else the wrist turns over the bin, only the wrist moving: step "level jaws" after "over box";
      3. no room for that turn there (the held object would hit the bin or another object): the wrist turns right
         after the lift, where the arm is highest and clear of everything (step "turn level" after "lift"), and the
         move to the bin is planned again from there with the jaws level all the way;
      4. neither: RuntimeError, so plan_task tries another grasp height / posture / roll instead of a plan that
         would release with the jaws turned."""
    steps = dict(plans)
    over = steps.get("over box")
    if not over:
        return plans
    q = [float(v) for v in over[-1]]
    if jaws_level(q):
        return plans
    limits = world.roll_limits()
    target = level_roll(q[4], limits)
    if target is not None and while_moving:
        blended = None
        for start in (0.0, 0.5):                         # turning all the way, else once clear of the pick place
            blended = world.blend_roll(over, float(over[0][4]), target, start)
            if blended is not None:
                break
        if blended is not None:
            print(f"  {arm}: the wrist turns {math.degrees(q[4]):+.0f} -> {math.degrees(target):+.0f} deg WHILE "
                  f"carrying it to the bin (jaws level, as at the start)")
            return [(label, blended if label == "over box" else path) for label, path in plans]
    if target is not None:
        turned = list(q)
        turned[4] = target
        if world.turn_is_free(q, turned):
            print(f"  {arm}: over the bin the wrist turns {math.degrees(q[4]):+.0f} -> {math.degrees(target):+.0f} "
                  f"deg (jaws level, as at the start)")
            out = []
            for label, path in plans:
                out.append((label, path))
                if label == "over box":
                    out.append(("level jaws", [q, turned]))
            return out
    # 3. turn somewhere with more room, then go to the same point over the bin with the jaws level
    world.show(q)
    over_xyz = world.tcp()
    start, roll = list(world.start_q), world.checker.fixed_joint_offsets.get(world._roll_offset)
    try:
        for anchor, rise in LEVEL_TURN_PLACES:
            out = _turn_level_at(world, plans, anchor, rise, over_xyz, limits, drop_posture, seed, pick_posture)
            if out is not None:
                where = f"{100 * rise:.0f} cm above the {'lift' if anchor == 'lift' else 'bin'}" if rise else \
                    "after the lift"
                print(f"  {arm}: no room to turn the wrist over the bin: it turns {where} and goes to the bin with "
                      f"the jaws level")
                return out
    finally:
        world.set_start(start)                           # as plan_task left it (the steps above change it)
        if roll is not None:
            world.checker.fixed_joint_offsets[world._roll_offset] = roll
    raise RuntimeError(f"no room to turn the jaws level for the release (wrist at {math.degrees(q[4]):+.0f} deg "
                       f"over the bin; also tried after the lift and up to "
                       f"{100 * max(r for _, r in LEVEL_TURN_PLACES):.0f} cm higher)")


# Where the wrist may turn level when there is no room over the bin, in order: (the step it starts from, how far
# straight up from there first [m]). Higher up the held object is clear of the bin's walls and the other objects.
LEVEL_TURN_PLACES = (("lift", 0.0), ("lift", 0.05), ("over box", 0.05), ("lift", 0.10), ("over box", 0.10))


def _turn_level_at(world, plans, anchor, rise, over_xyz, limits, drop_posture, seed, pick_posture="horizontal"):
    """plans with the jaws turned level at step `anchor`'s end, `rise` straight up from it first, then the way to
    over_xyz (the same point over the bin) with the jaws level: steps "raise" (when rise > 0), "turn level", then
    "over box". Starting from "over box", its first path is kept as "to the bin". None when that has no plan."""
    steps = dict(plans)
    if anchor not in steps:
        return None
    q = [float(v) for v in steps[anchor][-1]]
    added = []
    try:
        if rise > 0:
            world.show(q)
            up = np.asarray(world.tcp(), float) + [0.0, 0.0, rise]
            world.set_start(q)
            added += plan_sequence(world, q, [("raise", up.tolist(), ROUGH)], seed, postures={"raise": [
                pick_posture if anchor == "lift" else drop_posture]})
            q = [float(v) for v in added[-1][1][-1]]
        target = level_roll(q[4], limits)
        if target is None:
            return None
        turned = [*q[:4], target]
        if not world.turn_is_free(q, turned):
            return None
        added.append(("turn level", [q, turned]))
        world.set_start(turned)
        carry = plan_sequence(world, turned, [("over box", list(over_xyz))], seed,
                              postures={"over box": [drop_posture]})
    except RuntimeError:
        return None
    if not jaws_level(carry[0][1][-1]):
        return None
    out = []
    for label, path in plans:
        if label == "over box":
            if anchor == "over box":
                out.append(("to the bin", path))
                out += added
            out.append(carry[0])
            continue
        out.append((label, path))
        if label == anchor == "lift":
            out += added
    return out


def plan_drop(task, plans, start_q, obstacles, args):
    """The bin was moved while the object was picked: from start_q (holding it, after the lift) to over the bin at
    task.box (its new place), as plan_task plans the drop (the same drop point, height and posture as the plan's),
    and the wrist turned level there. Returns [("over box", path), maybe a level-jaws turn (with_level_jaws)] or raises
    RuntimeError."""
    from hardware.gripper import object_height, object_width
    from planning.kinematics import grasp_pose

    arm = task.arm
    to_arm = arm_from_table(arm)
    named = dict(plans)
    grasp_q, over_q = named["grasp"][-1], named["over box"][-1]
    o = (to_arm @ np.append(task.shape["xyz"], 1.0))[:3]
    top = max(o[2], 0.0)
    drop = drop_for(task, args)
    b = (to_arm @ np.array([*drop, 0.0, 1.0]))[:3]
    half_x, half_y, bin_height = bin_size(getattr(args, "box_size", None), getattr(args, "box_height", None))
    stl = object_stl(task.shape)
    held_radius = object_width(stl) / 2 if stl is not None else 0.03
    held_height = object_height(stl) if stl is not None else max(top, 0.01)
    # the drop as plan_task's rest(): the same height and posture as the plan had over the old bin, the grasp point
    # aimed short of (or past) the drop point when the object hangs sideways in the jaws
    over_point, over_tilt = grasp_pose(over_q)
    pick_point, pick_tilt = grasp_pose(grasp_q)
    drop_posture = "down" if over_tilt < 45.0 else "horizontal"
    pick_posture = "down" if pick_tilt < 45.0 else "horizontal"
    z = float(pick_point[2])
    ahead = 0.0
    if pick_posture == "down" and drop_posture == "horizontal":
        ahead = z - top / 2
    elif pick_posture == "horizontal" and drop_posture == "down":
        ahead = -(z - top / 2)
    out = np.asarray(b[:2], float) / max(np.linalg.norm(b[:2]), 1e-9)
    aim = [b[0] - out[0] * ahead, b[1] - out[1] * ahead, float(over_point[2])]
    opening = task.shape.get("open_cmd", GRIPPER_OPEN)
    world = planning_world(arm, grasp_q, args, gripper_open=opening / 100)
    world.level_tolerance_deg = getattr(args, "level_tolerance", 30.0)
    try:
        held_obstacles = []
        arm_turn = math.atan2(to_arm[1, 0], to_arm[0, 0])
        for box in obstacles["boxes"]:
            xy = (to_arm @ np.append(box["xyz"], 1.0))[:2]
            if box.get("yaw") is None:
                hx = hy = max(half_x, half_y)
                yaw = 0.0
            else:
                hx, hy, yaw = half_x, half_y, math.radians(box["yaw"]) + arm_turn
            held_obstacles.append(add_obstacle(world, *xy, hx, hy, bin_height + args.box_margin, yaw=yaw))
        for other, q in obstacles["arms"].items():
            if other != arm:
                held_obstacles.append(add_other_arm(world, to_arm, other, q))
        world.set_start(grasp_q)
        world.hold(grasp_q, [o[0], o[1], 0.0], held_radius, held_height, held_obstacles)
        start = list(map(float, start_q))                # the wrist roll as it is now: after the lift the grasp's,
        world.set_start(start)                            # over the bin maybe already turned level
        tolerances = over_box_tolerances(task, drop, half_x, half_y, args)
        point = ("over box", aim) if tolerances is None else ("over box", aim, tolerances)
        steps = plan_sequence(world, start, [point], args.seed, postures={"over box": [drop_posture]})
        if grasp_settings(task.shape.get("name"), task.shape.get("size")).get("level_jaws_at_drop", True):
            steps = with_level_jaws(world, steps, arm, drop_posture=drop_posture, seed=args.seed,
                                    pick_posture=pick_posture)
        return steps
    finally:
        world.reset(world.start_q)


def plan_carry_home(task, plans, start_q, obstacles, args):
    """Holding the object after the lift (at start_q): the way to the HOME pose with it (the wrist roll kept as it
    is: only the other joints go home), checked with the object in the jaws against the bins and the other arm,
    and the arm against everything. Home is out of the camera's view: from there the arm looks where its bin is
    (config/games/pick_and_place_simple.yaml home_before_drop). The straight move when it is free, else a search.
    Returns the joint path, or raises RuntimeError."""
    from hardware.gripper import object_height, object_width

    arm = task.arm
    to_arm = arm_from_table(arm)
    grasp_q = dict(plans)["grasp"][-1]
    o = (to_arm @ np.append(task.shape["xyz"], 1.0))[:3]
    half_x, half_y, bin_height = bin_size(getattr(args, "box_size", None), getattr(args, "box_height", None))
    stl = object_stl(task.shape)
    held_radius = object_width(stl) / 2 if stl is not None else 0.03
    held_height = object_height(stl) if stl is not None else max(float(o[2]), 0.01)
    opening = task.shape.get("open_cmd", GRIPPER_OPEN)
    world = planning_world(arm, grasp_q, args, gripper_open=opening / 100)
    try:
        held_obstacles = []
        arm_turn = math.atan2(to_arm[1, 0], to_arm[0, 0])
        for box in obstacles["boxes"]:
            xy = (to_arm @ np.append(box["xyz"], 1.0))[:2]
            if box.get("yaw") is None:
                hx, hy, yaw = max(half_x, half_y), max(half_x, half_y), 0.0
            else:
                hx, hy, yaw = half_x, half_y, math.radians(box["yaw"]) + arm_turn
            held_obstacles.append(add_obstacle(world, *xy, hx, hy, bin_height + args.box_margin, yaw=yaw))
        for other, q in obstacles["arms"].items():
            if other != arm:
                held_obstacles.append(add_other_arm(world, to_arm, other, q))
        world.set_start(grasp_q)
        world.hold(grasp_q, [o[0], o[1], 0.0], held_radius, held_height, held_obstacles)
        start = list(map(float, start_q))
        world.set_start(start)
        goal = list(HOME_Q)
        goal[4] = start[4]                               # the wrist as it holds the object
        for mode in ("direct", "rrt"):
            world.path_mode = mode
            route = world.find_path(goal, args.seed)
            if route is not None:
                return [list(map(float, q)) for q in route.path]
        raise RuntimeError("no way home with the object held")
    finally:
        world.reset(world.start_q)


def drop_for(task, args):
    """The TABLE xy the object is released over in its bin (state_machine/coordinator.py bin_drop: near the arm's
    side; the simple game: the bin's centre, or where the arm reaches in the bin). The simple game
    (args.drop_centre_first) sets the bins' drop rule here as well: this may run in the planner's own process, which
    does not have the game's settings. A drop moved off the centre is printed."""
    centre_first = bool(getattr(args, "drop_centre_first", False))
    if centre_first:
        bins_from_args(args)
    base = arm_config.base(task.arm)
    xy = [base["x"], base["y"]]
    drop = np.asarray(bin_drop(task.box, xy), float)
    centre = np.asarray(task.box["xyz"][:2], float)
    moved = float(np.linalg.norm(drop - centre))
    if centre_first and moved > 1e-6:
        print(f"  {task.arm}: the {task.box.get('colour') or ''} bin's centre is {100 * reach(centre, xy):.1f} cm from "
              f"its base (out of reach over a bin): released "
              f"{100 * moved:.1f} cm from "
              f"the centre, inside the bin {100 * bin_room(task.box, drop):.1f} cm from its wall, "
              f"{100 * reach(drop, xy):.1f} cm from the base")
    return drop


DROP_ROOM_MARGIN = 0.005   # [m] the pose over the bin stays this much inside the room around the release point


def drop_room(task, drop, half_x, half_y):
    """How far the release point (TABLE xy) is from the nearest wall of its bin [m] (the bin's footprint turned by
    its yaw; without a yaw: a square of its short side)."""
    d = np.asarray(drop, float)[:2] - np.asarray(task.box["xyz"], float)[:2]
    yaw = task.box.get("yaw")
    if yaw is None:
        side = min(half_x, half_y)
        return float(min(side - abs(d[0]), side - abs(d[1])))
    c, s_ = math.cos(math.radians(float(yaw))), math.sin(math.radians(float(yaw)))
    local = np.array([c * d[0] + s_ * d[1], -s_ * d[0] + c * d[1]])
    return float(min(half_x - abs(local[0]), half_y - abs(local[1])))


def over_box_tolerances(task, drop, half_x, half_y, args):
    """The tolerances the pose over the bin is planned with (planning/pick_planner.py plan_sequence): the simple
    game (args.drop_centre_first) never more than the room around the release point (drop_room) less
    DROP_ROOM_MARGIN: a release at the edge of the arm's reach is only DROP_EDGE inside the wall, and a ROUGH pose
    there dropped the object outside the bin. None: as before (PRECISE, then ROUGH)."""
    if not getattr(args, "drop_centre_first", False):
        return None
    loosest = max(0.003, min(ROUGH, drop_room(task, drop, half_x, half_y) - DROP_ROOM_MARGIN))
    return [min(PRECISE, loosest), loosest] if loosest > PRECISE else [loosest]


SWEEP_HEIGHT = 0.012      # [m] the fingertips over the table during a sweep
SWEEP_ABOVE = 0.13        # [m] the grasp point over the table before and after it (over the tallest object)


def plan_sweep(arm, start_q, obstacles, args, lines):
    """Plan a sweep of the CLOSED gripper through a pile (planning/sweep.py): for the first path in `lines` (two or more TABLE-frame XY waypoints) that has one, the plan [("above sweep", path), ("sweep down", ...), ("sweep", ...),
    ("sweep up", ...)]: over the start, straight down to SWEEP_HEIGHT over the table, along the sweep waypoints and straight up. The other objects are NOT obstacles (they are what is pushed); the bins, the
    table and the other arm are. The gripper pointing down, else level (farther out). RuntimeError: no line has
    a plan."""
    from hardware.gripper import tip_below_grasp

    to_arm = arm_from_table(arm)
    world = planning_world(arm, start_q, args, gripper_open=0.0)
    world.level_tolerance_deg = getattr(args, "level_tolerance", 30.0)
    world.stall_iterations = getattr(args, "ik_stall", 30) or None
    world.deadline = None
    world.path_mode = "direct"                         # straight lines in space, never a search through the pile
    try:
        half_x, half_y, bin_height = bin_size(getattr(args, "box_size", None), getattr(args, "box_height", None))
        arm_turn = math.atan2(to_arm[1, 0], to_arm[0, 0])
        for box in obstacles["boxes"]:
            xy = (to_arm @ np.append(box["xyz"], 1.0))[:2]
            if box.get("yaw") is None:
                add_obstacle(world, *xy, max(half_x, half_y), max(half_x, half_y), bin_height + args.box_margin)
            else:
                add_obstacle(world, *xy, half_x, half_y, bin_height + args.box_margin,
                             yaw=math.radians(box["yaw"]) + arm_turn)
        for other, q in obstacles["arms"].items():
            if other != arm:
                add_other_arm(world, to_arm, other, q)
        if tower := obstacles.get("sweep_tower"):
            site, top, width = tower
            x, y, height = (to_arm @ [*site, top, 1.])[:3]
            add_column(world, x, y, width / math.sqrt(2), max(.001, height))
        error = None
        for line in lines:
            start, end = line[0], line[-1]
            arc = len(line) > 2
            waypoints = [(to_arm @ [*point, 0., 1.])[:3] for point in line]
            a, b = waypoints[0], waypoints[-1]
            for posture, below in (("down", tip_below_grasp()), ("horizontal", LEVEL_JAW_BELOW)):
                z = below + SWEEP_HEIGHT + max(float(getattr(args, "clearance", 0.005)), 0.0)
                points = [("above sweep", [a[0], a[1], a[2] + SWEEP_ABOVE]),
                          ("sweep down", [a[0], a[1], a[2] + z], [PRECISE]),
                          *(("sweep", [x, y, floor + z], .003 if arc else PRECISE)
                            for x, y, floor in waypoints[1:]),
                          ("sweep up", [b[0], b[1], b[2] + SWEEP_ABOVE])]
                world.set_start(start_q)
                try:
                    plans = plan_sequence(world, start_q, points, args.seed,
                                          postures={label: [posture] for label, *_ in points}, seed_tries=1,
                                          straight_sweep=arc)
                except RuntimeError as exc:
                    error = exc
                    continue
                if arc:
                    approach, down, *segments, up = plans
                    path = list(segments[0][1])
                    for _, segment in segments[1:]:
                        path.extend(segment[1:])
                    plans = [approach, down, ("sweep", path), up]
                print(f"  {arm}: sweep from x {start[0]:.2f} y {start[1]:.2f} to x {end[0]:.2f} y {end[1]:.2f} "
                      f"(TABLE), the gripper {posture}")
                return plans
        raise RuntimeError(f"no sweep has a plan ({error})" if error is not None else "no line to sweep along")
    finally:
        world.touch_table(None)
        world.reset(world.start_q)


def stack_fixed_finger_shift(side, clearance):
    """Signed TCP shift toward the fixed jaw to put its face `clearance` outside a square."""
    from hardware.gripper import jaw_table

    geometry = jaw_table()[2]
    tcp_to_fixed = geometry["grasp_x"] - geometry["fixed_face_x"]
    return side / 2 + clearance - tcp_to_fixed


def stack_points(support, source_floor_z, grasp_z, pick_xy, tcp_shift):
    """Translate the successful pick to the tower and keep its asymmetric jaw offset in the radial frame."""
    turn = math.atan2(support[1], support[0]) - math.atan2(pick_xy[1], pick_xy[0])
    c, sn = math.cos(turn), math.sin(turn)
    xy = np.asarray(support[:2]) + np.array([[c, -sn], [sn, c]]) @ tcp_shift
    z = support[2] + grasp_z - source_floor_z + 0.002
    return [("over handoff", [*xy, z + 0.045], [PRECISE]),
            ("place", [*xy, z], [0.004]),
            ("leave handoff", [*xy, z + 0.045], [PRECISE])]


def plan_task(task, start_q, obstacles, args, handoff_xyz=None):
    """Plan the whole task in the arm's frame. Returns ([(label, path)], grasp z) or raises RuntimeError."""
    if "held_offset" in task.shape:
        from planning.held_stack import plan_held_stack
        return plan_held_stack(task, start_q, obstacles, args)
    arm = task.arm
    to_arm = arm_from_table(arm)
    o = (to_arm @ np.append(task.shape["xyz"], 1.0))[:3]
    stacking = "tower_support" in task.shape
    deep_pick = stacking and task.shape.get("deep_pick_only", False)
    drop = handoff_xyz[:2] if stacking else drop_for(task, args)
    half_x, half_y, bin_height = bin_size(getattr(args, "box_size", None), getattr(args, "box_height", None))
    b = (to_arm @ np.array([*drop, 0.0, 1.0]))[:3]
    top = max(o[2], 0.0)
    opening = task.shape.get("open_cmd", GRIPPER_OPEN)        # the jaws open only as wide as this shape needs
    world = planning_world(arm, start_q, args, gripper_open=opening / 100)
    world.level_tolerance_deg = getattr(args, "level_tolerance", 30.0)
    world.stall_iterations = getattr(args, "ik_stall", 30) or None
    # args.plan_timeout [s]: stop (PlanTimeout) after this long, keeping the grasp options tried so far; a plan of
    # the same object with task.shape["plan_progress"] skips them (goes on where the last one stopped)
    budget = getattr(args, "plan_timeout", None)
    world.deadline = time.monotonic() + float(budget) if budget else None
    progress = task.shape.get("plan_progress") or {"tried": {}, "error": None}
    tried = dict(progress.get("tried") or {})
    try:
        neighbours, boxes_xy = [], []
        neighbour_bodies, placed = [], []      # their bodies and (mark, xy, height): what the fingers may push
        arm_turn = math.atan2(to_arm[1, 0], to_arm[0, 0])            # TABLE -> this arm's frame
        for other in obstacles["shapes"]:
            if other is task.shape or other is task.shape.get("origin"):
                continue
            xyz = other.get("handoff_xyz") if other["state"] == "handoff" else other["xyz"]
            xy = (to_arm @ np.append(xyz, 1.0))[:2]
            fp = neighbour_footprint(other, xy, args, math.degrees(arm_turn))
            if fp is None:                     # the other objects are not obstacles (the gripper may push them)
                continue
            if fp.polygon is not None:         # its real outline, turned as the camera sees it
                neighbour_bodies.append(add_prism(world, fp.polygon, max(xyz[2], 0.01)))
            elif getattr(args, "neighbour_radius", -1.0) < 0:
                neighbour_bodies.append(add_column(world, *xy, fp.radius, max(xyz[2], 0.01)))   # its own size
            else:
                neighbour_bodies.append(add_obstacle(world, *xy, fp.radius, fp.radius, max(xyz[2], 0.01)))   # the old
            neighbours.append(fp)                                                              # square columns
            placed.append((other, xy, max(xyz[2], 0.01)))
        # The grasp options that failed in an earlier plan of this object failed among the objects that stood round it
        # THEN: one of them gone since (taken by an arm: a pile is taken apart from its outside), they are tried again
        scene = tuple(sorted((round(float(xy[0]), 3), round(float(xy[1]), 3)) for _, xy, _ in placed))
        if progress.get("scene") is not None and tuple(progress["scene"]) != scene:
            print(f"  {arm}: the objects round it have changed since its last plan: every grasp option again")
            tried, progress = {}, {"tried": {}, "error": None}
        held_obstacles = []                    # what the held object must not touch: the bins and the other arm
        for box in obstacles["boxes"]:
            xy = (to_arm @ np.append(box["xyz"], 1.0))[:2]
            if box.get("yaw") is None:         # its angle unknown: a square of its long side
                hx = hy = max(half_x, half_y)
                yaw = 0.0
            else:                              # the bin's footprint (STL), turned as the camera sees it
                hx, hy, yaw = half_x, half_y, math.radians(box["yaw"]) + arm_turn
            boxes_xy.append((xy, yaw, hx, hy))
            held_obstacles.append(add_obstacle(world, *xy, hx, hy, bin_height + args.box_margin, yaw=yaw))
        for other, q in obstacles["arms"].items():
            if other != arm:
                held_obstacles.append(add_other_arm(world, to_arm, other, q))
        from hardware.gripper import object_height, object_width

        stl = object_stl(task.shape)
        held_width = object_width(stl) if stl is not None else 0.06
        held_radius = held_width / 2                       # widest: any orientation
        held_height = object_height(stl) if stl is not None else max(top, 0.01)

        if task.kind == TO_HANDOFF:
            h = (to_arm @ np.array([*handoff_xyz[:2], 0.0, 1.0]))[:3]
            # the simple game: put down within PRECISE of the chosen spot (its neighbours were kept clear of THAT
            # point; ROUGH put it ~3 cm nearer one); the old game as before
            put_tolerance = ([PRECISE],) if getattr(args, "drop_centre_first", False) else ()
            rest = lambda z, *_: [("over handoff", [h[0], h[1], top + args.lift]),
                                  ("place", [h[0], h[1], z], *put_tolerance),
                                  ("leave handoff", [h[0], h[1], top + args.approach])]
            if stacking:
                support = (to_arm @ [*handoff_xyz[:2], task.shape["tower_support"], 1.])[:3]
                source_floor_z = (to_arm @ [*task.shape["xyz"][:2], 0., 1.])[2]
                if task.shape["tower_support"] > 0:
                    # A small solid core keeps the carry clear of the tower built so far.
                    core = add_column(world, *support[:2], task.shape["cube_side"] * 0.4,
                                      max(0.001, support[2] - world.checker.collision_margin_m))
                    held_obstacles.append(core)
                for site, top, width in task.shape.get("other_towers", ()):
                    x, y, height = (to_arm @ [*site, top, 1.])[:3]
                    body = add_column(world, x, y, width / math.sqrt(2), max(.001, height))
                    held_obstacles.append(body)
            place_postures = postures_for(h, args)
        else:
            h = None
            # The jaws at least --drop-above over the rim, and the object's bottom (it hangs z below the grasp point:
            # it stood on the table, grasped z up) above the bin as the planner sees it (rim + --box-margin) plus
            # --drop-clearance: a high grasp is carried higher.
            drop_z = lambda hang: max(bin_height + args.drop_above, top + args.lift,
                                      bin_height + args.box_margin + getattr(args, "drop_clearance", 0.01) + hang)
            out = np.asarray(b[:2], float) / max(np.linalg.norm(b[:2]), 1e-9)      # away from the base, at the bin

            def rest(z, pick_posture="horizontal", drop_posture="horizontal"):
                """Over the bin, for a drop in drop_posture of an object picked in pick_posture (grasped z up from its
                base). Turned from top-down to level, the object comes to lie along the jaws, its centre z - top/2
                ahead of the grasp point and its side (its half width) the lowest part: the grasp point is aimed
                that much short of the drop point, and lower. Turned the other way, the reverse."""
                ahead, hang = 0.0, z                     # dropped as picked: the object hangs z below the grasp point
                if pick_posture == "down" and drop_posture == "horizontal":
                    ahead, hang = z - top / 2, held_radius
                elif pick_posture == "horizontal" and drop_posture == "down":
                    ahead, hang = -(z - top / 2), held_radius
                xy = np.asarray(b[:2], float) - out * ahead
                tolerances = over_box_tolerances(task, drop, half_x, half_y, args)
                point = [xy[0], xy[1], drop_z(hang)]
                return [("over box", point) if tolerances is None else ("over box", point, tolerances)]
            place_postures = ["horizontal", "down"]
        error = None
        # one posture for the whole pick (above, down, lift: a straight descent); the other one if that fails.
        # A pose that exists is found in ~10 ms, but each failed search takes ~1.5 s, and a grasp height that is out
        # of reach fails for every random start. So scan every height with ONE start first and only then give the
        # same heights the other starts (before: 3 starts per height, ~20 s for an object whose lowest heights are
        # out of reach).
        # A top-down grasp is tried with each of the best wrist rolls (down_rolls); the wrist turns at the start
        # pose, before the arm moves (checked collision-free), and the whole pick and carry keep that roll. With
        # --turn-while-moving it turns during the move to the object instead, where that is collision-free.
        settings = grasp_settings(task.shape.get("name"), task.shape.get("size"))
        postures = postures_for(o, args)
        if isinstance(settings.get("postures"), list) and getattr(args, "pick_posture", "auto") != "level":
            postures = [p for p in settings["postures"] if p in ("horizontal", "down")] or postures
        yaw = task.shape.get("yaw")
        yaw_arm = None if yaw is None else float(yaw) - arm_config.base(arm)["yaw_deg"]
        if task.shape.get("lying") and yaw_arm is not None:
            # lying on its side (perception/lying.py; yaw: its long axis): taken from above when it can be, the jaws
            # closing ACROSS it (square to its long sides), whatever the object's own settings say standing up
            settings = {**settings, "faces": 180, "fixed_finger_on_face": False, "min_finger_cover": 0.012}
            yaw_arm += 90.0
            if getattr(args, "pick_posture", "auto") != "level":
                postures = ["down", "horizontal"]
            print(f"  {arm}: it lies on its side: the jaws close across it")
        def pickup_heights(posture, over_top=False):
            if not deep_pick:
                return grasp_heights(top, posture, args, settings, over_top)
            from hardware.gripper import tip_below_grasp

            below = tip_below_grasp() if posture == "down" else LEVEL_JAW_BELOW
            # Use one pickup depth with fingertip clearance above the calibrated table.
            return np.array([source_floor_z + below + .005])

        if deep_pick:
            postures.sort(key=lambda posture: posture != "down")
        half = held_radius                                   # the object's widest half: what it needs to turn
        room = all(other.distance(o[:2]) >= half for other in neighbours)
        variants = []                                        # (posture, wrist roll, level grasp over its top)
        for posture in postures:
            if posture == "down":
                variants += [(posture, roll, False) for roll in down_rolls(
                    world, start_q, o[:2], opening, neighbours, boxes_xy, args, faces=settings.get("faces"),
                    yaw=yaw_arm, room_to_turn=room and "fixed_face_clearance" not in task.shape, fixed_on_face=bool(settings.get("fixed_finger_on_face")))]
            elif len(pickup_heights(posture)):
                variants += [(posture, roll, False) for roll in side_rolls(arm, start_q, args, world.roll_limits())]
        if (not deep_pick and settings.get("level_over_top", True) and getattr(args, "pick_posture", "auto") != "level"
                and not any(v[0] == "horizontal" for v in variants)):
            # too short for a level grasp below its top: level with the grasp point over it (the fingers still
            # cover --level-min-contact of it) as the last resort; it reaches farther than top-down (~42 vs ~35 cm)
            variants += [("horizontal", roll, True) for roll in side_rolls(arm, start_q, args, world.roll_limits())]
        if task.shape.get("inspect_stack"):
            variants.sort(key=lambda variant: variant[0] != "down")
        turned = {}

        def turn(roll):
            """The start pose with the wrist at `roll`, or None when the turn is not collision-free."""
            q = list(start_q)
            q[4] = roll
            if abs(roll - float(start_q[4])) < 1e-6:
                return q
            if roll not in turned:
                turned[roll] = q if world.turn_is_free(start_q, q) else None
            return turned[roll]

        # config/grasping.yaml touch_table [m]: the lowest grasp height of this object puts the fingertips that far
        # below the table top (they press onto it before the jaws close); the descent and the lift of that grasp may
        # touch the table (World.touch_table), down to that plus 2 mm
        press = None if deep_pick or task.shape.get("avoid_table_contact") else settings.get("touch_table")
        touch = {}                                           # posture -> its grasp height touching the table
        # args.fixed_finger_clearance (the simple tree): the grasp point moved from the object's centre towards
        # the fixed finger by fixed_finger_shift (the fixed finger is only ~30 mm from the grasp point and would come
        # down on a wide object; the wide-open moving finger has room, and pushes the object against the fixed one
        # as it closes). Which way: the jaws' axis at a pose for the object's centre with this posture and roll.
        shift = fixed_finger_shift(held_radius, args)
        offsets = {}                                         # (posture, roll) -> the grasp point's xy offset

        down_shift = shift
        if "fixed_face_clearance" in task.shape:
            down_shift = stack_fixed_finger_shift(task.shape["cube_side"], task.shape["fixed_face_clearance"])

        def offset(posture, roll, start, z, seed):
            key = (posture, round(float(roll), 4))
            signed_shift = down_shift if posture == "down" else shift
            if abs(signed_shift) < 1e-6:
                return np.zeros(2)
            if key not in offsets:
                world.set_start(start)
                world.drop_held()
                probe = world.find_pose([o[0], o[1], z], seed, tolerance=ROUGH, posture=posture)
                axis = None if probe is None or not probe.success else world.jaw_axis(probe.joint_positions)
                flat = None if axis is None else np.asarray(axis[:2], float)
                if flat is None or np.linalg.norm(flat) < 0.7:   # no pose, or the jaws close up and down: none
                    offsets[key] = np.zeros(2)
                else:
                    offsets[key] = -signed_shift * flat / np.linalg.norm(flat)
                    print(f"  {arm}: grasp point offset {1000 * signed_shift:+.0f} mm toward the fixed finger")
            return offsets[key]

        task_opening = opening

        def attempt(posture, roll, z, seed, tries, contact=None):
            # a level grasp may open wider (config/grasping.yaml level_open_extra_mm): its jaws, checked here,
            # are the ones the arm opens (arm_worker grasp: the same function)
            opening = opening_for_posture(arm, settings, task_opening, posture,
                                          extra_side_mm=task.shape.get("side_opening_extra_mm", 0.0))
            if opening != task_opening:
                print(f"    {posture} grasp: the gripper opens to {opening:.1f} (not {task_opening:.1f})")
            start = turn(roll)
            if start is None:
                raise RuntimeError(f"no room to turn the wrist to {math.degrees(roll):.0f} deg at the start pose")
            world.set_start(start)
            world.drop_held()
            world.set_gripper(opening / 100)           # open again: an earlier try may have closed them
            # placing or dropping: the posture it was picked with first. A top-down grasp carried with the gripper
            # level swings the object up sideways (a tall one sticks out ~9 cm past the jaws, over the bin's rim).
            place = [posture] + [p for p in place_postures if p != posture]
            if h is not None and getattr(args, "drop_centre_first", False):
                # the simple game's put-down for the other arm: as it was picked. Turned (top-down to level or back),
                # the object would come to lie along the jaws, its centre centimetres from the point planned (the
                # other arm's plans then avoid the wrong place; in the simulator it touched the other arm's grasp)
                place = [posture]

            def touch_command():
                """The gripper command where the jaws touch the object: the fingertips its (widest) width apart,
                from this arm's measured fingertip distances; not measured: the older jaw model."""
                width = task.shape["cube_side"] if posture == "down" and "fixed_face_clearance" in task.shape else held_width
                touch = command_for_tip_gap(arm, width) if stl is not None else None
                if touch is None and stl is not None:
                    touch = open_command(width, margin=0.0)
                return opening if touch is None else touch

            target_body = None

            def on_reached(label, q):
                nonlocal target_body
                if label == "grasp" and target_body is not None:
                    # The open approach must clear the target. The jaws then close on it.
                    remove_bodies(world, [target_body])
                    target_body = None
                if label == "grasp" and getattr(args, "close_check", True):
                    # the jaws close from the opening until they touch the object: the moving jaw's sweep must not
                    # hit a neighbour, a bin or the table (else this grasp has no plan: the next roll / posture).
                    # Where they touch: the fingertips the object's (widest) width apart, from this arm's measured
                    # fingertip distances (config/calibration/<arm>/gripper.yaml, the same as the opening and the
                    # planner's jaws); not measured: the older jaw model
                    touch = touch_command()
                    if touch < opening and not world.closing_is_free(q, opening / 100, touch / 100):
                        raise RuntimeError("closing the gripper at 'grasp' is not collision-free")
                    # from here on the jaws are closed on it (the lift and the carry); the moving jaw rotates, so
                    # closed it is not where it was open
                    world.set_gripper(min(touch, opening) / 100)
                if label == "grasp" and getattr(args, "hold_check", True):
                    world.hold(q, [o[0], o[1], source_floor_z if stacking else 0.0],
                               held_radius, held_height, held_obstacles)
                elif label == "place" and h is not None:
                    # put down on the handoff point: no longer held, and in the way of the gripper leaving it
                    # (the move away may start touching it, but must not touch it again once clear)
                    world.drop_held()
                    if getattr(args, "close_check", True):
                        # the jaws open there (from where they hold it to the opening, as the release does): the
                        # moving jaw's sweep must not hit a neighbour (into a bin nothing is near; here it is)
                        touch = touch_command()
                        if touch < opening and not world.closing_is_free(q, touch / 100, opening / 100):
                            raise RuntimeError("opening the gripper at 'place' is not collision-free")
                        world.set_gripper(opening / 100)       # open as it leaves
                    if not stacking:
                        add_column(world, h[0], h[1], held_radius, held_height)

            # into a bin: config/grasping.yaml drop_posture: level (default: the gripper level over the bin, the
            # object released from its side), pick (as it was picked) or down; the other one when that has no plan
            how = settings.get("drop_posture", "level")
            gx, gy = np.asarray(o[:2], float) + offset(posture, roll, start, z, seed)
            drops = (place if how == "pick" or h is not None else
                     ["horizontal", "down"] if how == "level" else ["down", "horizontal"])
            for i, drop in enumerate(drops if h is None else [None]):
                if h is None:
                    world.set_start(start)
                    world.drop_held()
                    world.set_gripper(opening / 100)   # the plan starts again from the open jaws
                try:
                    if stacking:
                        side = task.shape["cube_side"]
                        if yaw_arm is None:
                            target_body = add_column(world, *o[:2], side / math.sqrt(2), top)
                        else:
                            target_body = add_obstacle(world, *o[:2], side / 2, side / 2, top,
                                                       yaw=math.radians(yaw_arm))
                    plans = plan_sequence(world, start, [
                        ("above shape", [gx, gy, top + args.approach], .004) if stacking and posture == "down"
                        else ("above shape", [gx, gy, top + args.approach]),
                        ("grasp", [gx, gy, z]),
                        ("lift", [gx, gy, top + args.lift]),
                        *([] if task.shape.get("inspect_stack") else
                          stack_points(support, source_floor_z, z, o[:2], [gx - o[0], gy - o[1]])
                          if stacking else rest(z, posture, drop)),
                    ], seed, postures={"above shape": [posture], "grasp": [posture], "lift": [posture],
                                       "over handoff": place, "place": place,
                                       "leave handoff": place, "over box": [drop] if drop else place},
                        seed_tries=tries, on_reached=on_reached,
                        grasp_tolerance=.003 if stacking else getattr(args, "grasp_tolerance", None),
                        straight_grasp=stacking and posture == "down",
                        touch_table=({"grasp": float(press) + 0.002, "lift": float(press) + 0.002}
                                     if touch.get(posture) is not None and abs(z - touch[posture]) < 1e-6 else None),
                        touch_whole_arm=bool(settings.get("touch_table_arm", False)),
                        # the way down onto the object and back up: the fingers may push a neighbour aside
                        touch_objects=(("grasp", "lift"), neighbour_bodies) if contact is not None else None)
                    break
                except RuntimeError as exc:
                    if h is not None or "over box" not in str(exc) or i == len(drops) - 1:
                        raise
                    print(f"    no {drop} drop over the bin: trying {drops[i + 1]}")
                finally:
                    if target_body is not None:
                        remove_bodies(world, [target_body])
                        target_body = None
            if start is not start_q and abs(start[4] - float(start_q[4])) > 1e-6:
                label, path = plans[0]
                moving = None
                if getattr(args, "turn_while_moving", False) and not stacking:
                    # the wrist turns WHILE the arm goes to the object (checked without the object held: the hold
                    # starts at the grasp, after this move); not collision-free: it turns first, as before
                    held, world.checker.attached = world.checker.attached, []
                    try:
                        moving = world.blend_roll(path, float(start_q[4]), float(start[4]))
                    finally:
                        world.checker.attached = held
                    print(f"  {arm}: the wrist turns {math.degrees(start_q[4]):+.0f} -> {math.degrees(start[4]):+.0f} deg "
                          + ("WHILE going to the object" if moving is not None else
                             "first (turning on the way is not collision-free)"))
                plans[0] = (label, moving if moving is not None else [list(start_q), *path])   # else: turn first
            if h is None and settings.get("level_jaws_at_drop", True):
                deadline, world.deadline = world.deadline, None     # found already: the level jaws finish
                try:
                    plans = with_level_jaws(world, plans, arm, drop_posture=drop, seed=seed, pick_posture=posture,
                                            while_moving=getattr(args, "turn_while_moving", False))
                finally:
                    world.deadline = deadline
            return plans

        def done(posture, roll, plans, z, over_top=False, contact=None):
            how = f"{posture} grasp" + (f", wrist roll {math.degrees(roll):+.0f} deg" if posture == "down" else "") \
                + (", over its top" if over_top else "") \
                + ("" if contact is None else ", the fingers may touch a neighbour" if contact == 0 else
                   f", the fingers may push a neighbour up to {1000 * contact:.0f} mm")
            print(f"  {arm}: {how} ({100 * np.hypot(*o[:2]):.0f} cm from its base)")
            if args.gui:
                for _, path in plans:
                    world.start_q = list(path[0])
                    world.play(path)
            return plans, z

        retry = (args.seed + 1, SEED_TRIES - 1)
        passes = [(args.seed, 1), retry] if SEED_TRIES > 1 else [(args.seed, 1)]
        # The closed-form IK with path "direct" (the simple game) has no random start: another seed finds exactly
        # what the first one did, so the second pass only cost time (two thirds of a plan that fails)
        one_answer = world.ik_method == "analytic" and world.path_mode == "direct"
        if one_answer:
            passes = [(args.seed, 1)]
        if tried:
            print(f"  {arm}: going on from the last plan of this object ({len(tried)} grasp option(s) tried before)")
        # args.contact_depths (config/games/pick_and_place_simple.yaml): every grasp option is first planned keeping
        # clear of the other objects (contact None); with no plan at all, again with the fingers allowed that far
        # into a neighbour's place on the way down onto the object and back up (0: up to touching it; more: pushing
        # it aside), the smallest depth first (objects standing close together leave no room for two fingers:
        # neighbour_cores). The carry, the held object and the rest of the arm never touch one.
        depths = sorted({float(d) for d in (getattr(args, "contact_depths", None) or []) if float(d) >= 0})
        cores = []
        for contact in [None] + (depths if neighbour_bodies else []):
            if contact is not None:
                print(f"  {arm}: no plan clear of the other objects: the fingers may "
                      + ("touch a neighbour" if contact == 0 else f"push a neighbour up to {1000 * contact:.0f} mm"))
                world.drop_held()
                remove_bodies(world, cores)
                cores = neighbour_cores(world, placed, args, contact)
            for seed, tries in passes:
                down_out_of_reach = False
                for posture, roll, over_top in variants:
                    if posture == "down" and down_out_of_reach:
                        continue                          # another wrist roll does not change how far the arm reaches
                    heights = pickup_heights(posture, over_top)
                    if press is not None and len(heights):         # the level grasp over its top too (a short object)
                        from hardware.gripper import tip_below_grasp

                        reach_down = tip_below_grasp() if posture == "down" else LEVEL_JAW_BELOW
                        touch[posture] = round(reach_down - float(press), 4)
                        heights = np.concatenate([[touch[posture]], heights[heights > touch[posture] + 1e-6]])
                    if stacking and not deep_pick and posture == "down":
                        from hardware.gripper import tip_below_grasp

                        shallow = top + tip_below_grasp() - 0.005
                        heights = np.r_[shallow, heights[np.abs(heights - shallow) > 1e-6]]
                    if not len(heights) and seed == args.seed:
                        print(f"  {arm}: a {100 * top:.1f} cm object is too short for a {posture} grasp")
                    reach_misses = []
                    for i, z in enumerate(heights):
                        option = (int(seed), posture, round(float(roll), 4), round(float(z), 4), bool(over_top),
                                  None if contact is None else round(contact, 4))
                        if option in tried:               # failed in an earlier plan of this object: as then
                            miss, stop = tried[option]
                            reach_misses.append(miss)
                            if stop:
                                break
                            continue
                        try:
                            plans = attempt(posture, roll, z, seed, tries, contact)
                        except PlanTimeout:
                            raise PlanTimeout(f"no plan within {float(budget):.0f} s",
                                              {"tried": tried, "error": None if error is None else str(error),
                                               "scene": scene}) from None
                        except RuntimeError as exc:
                            error = exc
                            off = re.search(r"best (\d+) mm off", str(exc))
                            reach_misses.append(off is not None and int(off.group(1)) >= 15)
                            stop = "grasp" not in str(exc) and "place" not in str(exc)
                            tried[option] = (reach_misses[-1], stop)
                            if stop:
                                break
                            continue
                        if seed == args.seed and i > 0 and SEED_TRIES > 1 and not one_answer:
                            # Found, but not at the lowest height: a lower one may only have missed its single quick
                            # try (near the edge of what the arm reaches level). Give those the other starts first, so
                            # the grasp is as low as possible (costs ~1-3 s, only for these picks; out of time: the
                            # one found).
                            for lower in heights[:i]:
                                try:
                                    return done(posture, roll, attempt(posture, roll, lower, *retry, contact), lower,
                                                over_top, contact)
                                except PlanTimeout:
                                    break
                                except RuntimeError:
                                    pass
                        if touch.get(posture) is not None and abs(z - touch[posture]) < 1e-6:
                            print(f"  {arm}: the fingertips press {1000 * float(press):.0f} mm onto the table at the grasp")
                        return done(posture, roll, plans, z, over_top, contact)
                    if posture == "down" and reach_misses and all(reach_misses) and np.hypot(*o[:2]) > DOWN_REACH:
                        down_out_of_reach = True          # far out and every height 15+ mm short: the arm does not get
                                                          # there (closer in, a miss that big is a collision, e.g. a bin
                                                          # wall, which another wrist roll may avoid)
        if error is None and progress.get("error"):
            error = RuntimeError(progress["error"])   # every option failed, some of them in an earlier plan
        raise RuntimeError(str(error) if error is not None else
                           f"no grasp height possible for a {100 * top:.1f} cm object ({', '.join(v[0] for v in variants)})")
    finally:
        world.deadline = None
        world.touch_table(None)
        if args.gui:
            world.close()
        else:
            world.reset(world.start_q)               # drop this plan's obstacles; the world is kept for the next
