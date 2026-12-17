"""Each arm's base (calibration/bases.yaml: x, y, z, yaw, roll, pitch in the TABLE frame) fitted to what the ZED sees of the arm: its
3D points (the depth cloud, through the camera calibration) against the arm's model (the URDF's meshes at the joint
angles the arm reports, with its joint offsets). No touching by hand and no sliders: the camera that the games see
with is the reference, so the arms' outlines and the planned positions agree with the picture.

ONLY THE BASE is fitted and saved. The joint offsets (calibration/<arm>/joint_offsets.yaml) are read,
never changed: they come from the joints' mechanical hard stops (LeRobot's recorded range matched to the stops of the
URDF's meshes, and the wrist_roll's stops read on the robot; see the commit "Calibration: joint offsets from the
mechanical hard stops"). Fitting them here too was dropped: the depth cannot pin them down (the even and the odd
poses, fitted apart, gave wrist_flex +5 and +12 deg on the same data) and it moved the hard-stop values.

    python <repo>/calibration/calibrate.py                      # its step 4: this for both arms, ONE save question
    fit --arm follower_blue     # one arm (the other stays where it is: at home)
    fit --arm both              # pink, then blue
    fit --arm both --yes        # save without asking
    fit --arm both --fit-poses 60   # more poses (default 50)
    fit --arm both --from-views     # no arm, no camera: fitted again from what the last fit saw (its .npz)
(from src/calibration/calibrate.py main([...]); --base-only is still accepted: it is what fit always does now)

The poses are chosen from a grid (POSE_GRID): only those the planner finds collision-free (the table with
FIT_CLEARANCE to spare, the other arm at home, the arm itself) and that the camera sees whole, then the most different
N of them (farthest-point sampling), visited in a short order, each move checked and, where the straight move is not
free, planned (RRT-Connect).

What is fitted, and what is not:
  * base x, y, z (its height) and yaw, always. It starts from the saved base AND from the guess "straight, the arms
    500 mm apart" (nominal_base: x 0, y +-0.25, yaw 0, level), each searched on a grid (+-6 cm, +-12 deg, then
    finer), the better one taken: a stale or wrong saved base does not matter.
  * roll and pitch (the base tilted): fitted, but KEPT only when one of them is at least TILT_MIN_DEG and the even and
    the odd poses, fitted apart, agree on both within TILT_AGREE_DEG; else the base stays level (0).
  * repeatability: the even and the odd poses are fitted apart (from the grid's start, not from the full fit) and
    must agree within HALVES_MM / HALVES_DEG; else it says so and saves only when answered y (never with --yes).
  * with both arms: how far apart the two bases came out (the guess: 500 mm), printed as a check, never forced.
  * shoulder_pan: a pan offset and the base's yaw turn the arm the same way; the camera cannot tell them apart. The
    yaw takes the whole turn (the pan offset stays as it is), which gives the same arm in the TABLE frame.
  * the joint offsets: read, not fitted (above).

The fit: a coarse grid of the base (+-4 cm, +-8 deg) for a start, then iterative closest point in 3D with all poses
at once: each seen point matched to the nearest model point (farther than the gate left out, the gate narrowing from
4 to 1.5 cm), then the base solved by robust least squares (point-to-plane on the mesh's normals, plus a little
point-to-point). Each pose's points are thinned to the same number, so every pose counts the same.

Every game reads the whole base through core/arms.py arm_from_table (and the planners place the other arm with it).

It prints the change and the fit (RMS before and after), saves outputs/calibrate/arm_fit_<arm>_views.npz (what it saw:
fit --from-views fits it again) and outputs/calibrate/arm_fit_<arm>.jpg (the model's
points before in red and after in green, on the picture) and asks before writing the base (calibration/bases.yaml and
config/arms.yaml, the old one kept as config/arms.yaml.bak). Run the camera calibration first (tape) if the camera
has moved.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
FIT_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")   # fit_arm(fit_offsets=True) only (analysis); fit() never
FIT_INDEX = tuple(JOINTS.index(j) for j in FIT_JOINTS)

# the poses tried [deg] (wrist_roll stays at the home roll): the grid, filtered and the most different N taken
POSE_GRID = {"shoulder_pan": (-50.0, -35.0, -20.0, -5.0, 10.0, 25.0, 40.0, 55.0),
             "shoulder_lift": (-60.0, -40.0, -20.0, 0.0, 20.0),
             "elbow_flex": (-10.0, 10.0, 30.0, 50.0, 70.0, 90.0),
             "wrist_flex": (-60.0, -30.0, 0.0, 30.0, 60.0)}
N_POSES = 50               # poses visited by default (--fit-poses); 30 until 2026-11-25
FIT_CLEARANCE = 0.05       # every pose and move keeps the gripper this far above the table [m]
SETTLE_S = 1.0             # wait at each pose before reading the joints and the camera [s]
MOVE_SPEED = 60.0          # the moves between the poses: top joint speed [deg/s] (25 until 2026-11-25) and
MOVE_ACCEL = 150.0         # speed-up [deg/s^2] (40). The speed does not matter to the fit: the joints and the camera
#                            are read with the arm standing still (SETTLE_S), at the angles it reports there

MODEL_VOXEL = 0.003       # the model's mesh points kept every 3 mm (sparser biases the matching)
PER_VIEW = 3000            # points per pose used (thinned evenly): every pose counts the same
NEAR_BASE = 0.60           # observed points this close to the arm's base (TABLE xy) [m]
ABOVE_TABLE = 0.015        # ... and this far above the table [m]
OTHER_ARM = 0.04           # ... and not this close to the other arm's model [m]
GATES = (0.04, 0.03, 0.02, 0.015)   # ICP: matches farther than this left out, narrowing [m]
HUBER = 0.004              # the robust loss's scale [m]: residuals beyond it count less (cables, depth noise)
JAC_STEP = np.array([1e-4, 1e-4, 1e-4, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01])   # gradient steps: x, y, z [m], yaw,
#                                                                               roll, pitch, offsets [deg]
FIT_RANGE = np.array([0.06, 0.06, 0.03, 15.0, 3.0, 3.0, 12.0, 12.0, 12.0])     # the most the fit moves each from its
#                                                                               start (the offsets: MAX_OFFSET_CHANGE_DEG)
X_SCALE = np.array([0.01, 0.01, 0.01, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
NOMINAL_HALF_SPACING = 0.25   # [m] the guess the fit also starts from: the arms 500 mm apart, straight (nominal_base)
COARSE = ((0.02, 0.06, 4.0, 12.0), (0.005, 0.02, 1.0, 4.0))   # the start's grid, coarse then fine around the best:
#                                                               (xy step, xy range [m], yaw step, yaw range [deg])
TILT_MIN_DEG = 0.3         # roll / pitch kept only when one of them is at least this ...
TILT_AGREE_DEG = 0.3       # ... and the even and the odd poses' fits agree on both within this (else level: 0)
HALVES_MM = 3.0            # the even and the odd poses' bases must agree within this [mm] (x, y, z) ...
HALVES_DEG = 0.5           # ... and this [deg] (yaw), else the base is not saved without asking
MAX_OFFSET_CHANGE_DEG = 12.0        # an offset's change is kept within this [deg]
MAX_SPREAD_DEG = 0.75      # an offset is saved only if the even and odd poses' fits agree within this [deg]
MIN_POINTS = 1500          # fewer points over all poses: no fit


# ---------------------------------------------------------------------------------------------- the arm's model
class ArmKinematics:
    """The URDF in PyBullet (no window): each link's mesh points and normals in the link's frame, and the links'
    frames in the arm's base frame for joint angles q [rad] (5) and the gripper (0-100)."""

    def __init__(self):
        import pybullet as p

        from core.paths import URDF

        self.p = p
        self.client = p.connect(p.DIRECT)
        self.body = p.loadURDF(str(URDF), useFixedBase=True, physicsClientId=self.client)
        infos = [p.getJointInfo(self.body, i, physicsClientId=self.client)
                 for i in range(p.getNumJoints(self.body, physicsClientId=self.client))]
        self.joint = {i[1].decode(): i[0] for i in infos}
        link_index = {i[12].decode(): i[0] for i in infos}
        surfaces = link_surfaces(URDF)
        self.links = [name for name in surfaces if name in link_index]
        self.link_index = [link_index[name] for name in self.links]
        self.local = np.vstack([surfaces[n][0] for n in self.links])     # each point in its own link's frame
        self.normals = np.vstack([surfaces[n][1] for n in self.links])
        self.link_of = np.concatenate([np.full(len(surfaces[n][0]), k) for k, n in enumerate(self.links)])
        self.jaw_range = infos[self.joint["gripper"]][8:10]
        self.roll_range = infos[self.joint["wrist_roll"]][8:10]   # the URDF's wrist_roll limits [rad]
        self.unfitted = np.isin(self.link_of, [k for k, n in enumerate(self.links) if n in UNFITTED_LINKS])

    def frames(self, q, gripper=50.0):
        """(R L x 3 x 3, t L x 3): each link's frame in the base frame."""
        p, c, body = self.p, self.client, self.body
        for name, value in zip(JOINTS, q):
            p.resetJointState(body, self.joint[name], float(value), physicsClientId=c)
        low, high = self.jaw_range
        p.resetJointState(body, self.joint["gripper"], low + (high - low) * float(np.clip(gripper, 0, 100)) / 100.0,
                          physicsClientId=c)
        R, t = [], []
        for index in self.link_index:
            state = p.getLinkState(body, index, computeForwardKinematics=True, physicsClientId=c)
            R.append(np.array(p.getMatrixFromQuaternion(state[5])).reshape(3, 3))
            t.append(state[4])
        return np.array(R), np.array(t)

    def points(self, q, gripper=50.0):
        """All the mesh points (n x 3) in the base frame."""
        R, t = self.frames(q, gripper)
        L = self.link_of
        return np.einsum("nij,nj->ni", R[L], self.local) + t[L]


def link_surfaces(urdf, spacing=None):
    """{link: (points n x 3, unit normals n x 3)} in the link's frame: every visual mesh of the URDF sampled over its
    triangles' surfaces (not only their corners: a flat face has corners far apart), about one point per `spacing`
    (MODEL_VOXEL) and kept one per voxel of that size."""
    import xml.etree.ElementTree as ET

    from perception.arm_model import _rpy_matrix
    from hardware.gripper import _stl_vertices

    spacing = MODEL_VOXEL if spacing is None else spacing
    rng = np.random.default_rng(0)
    out = {}
    for link in ET.parse(urdf).getroot().findall("link"):
        pts_all, nrm_all = [], []
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            origin = visual.find("origin")
            xyz = np.array([float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()])
            rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
            scale = np.array([float(v) for v in mesh.get("scale", "1 1 1").split()])
            tri = (_stl_vertices(urdf.parent / mesh.get("filename")) * scale).reshape(-1, 3, 3)
            tri = tri @ _rpy_matrix(rpy).T + xyz
            a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
            cross = np.cross(b - a, c - a)
            area = np.linalg.norm(cross, axis=1) / 2
            ok = area > 1e-12
            a, b, c, cross, area = a[ok], b[ok], c[ok], cross[ok], area[ok]
            normal = cross / (2 * area[:, None])
            count = np.maximum(1, np.ceil(2 * area / spacing ** 2).astype(int))
            which = np.repeat(np.arange(len(a)), count)
            r1, r2 = rng.random(len(which)), rng.random(len(which))
            flip = r1 + r2 > 1
            r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
            pts_all.append(a[which] + r1[:, None] * (b - a)[which] + r2[:, None] * (c - a)[which])
            nrm_all.append(normal[which])
        if pts_all:
            pts, nrm = np.vstack(pts_all), np.vstack(nrm_all)
            keep = np.unique(np.floor(pts / spacing).astype(np.int64), axis=0, return_index=True)[1]
            keep = np.sort(keep)
            out[link.get("name")] = (pts[keep], nrm[keep])
    return out


def _tree(pts):
    from scipy.spatial import cKDTree

    return cKDTree(pts)


def nearest(model_pts, query):
    """For each query point the distance to the nearest model point and its index."""
    return _tree(model_pts).query(query)


def base_matrix(base):
    """3 x 3: the base frame turned into TABLE (yaw, and roll / pitch when the base has them: core/arms.py)."""
    from core.arms import base_rotation

    return base_rotation(base)


def base_origin(base):
    return np.array([base["x"], base["y"], base.get("z", 0.0)])


def to_table(base, pts):
    """Base-frame points -> TABLE, for a base {x, y, yaw_deg[, z, roll_deg, pitch_deg]}."""
    return np.asarray(pts) @ base_matrix(base).T + base_origin(base)


def nominal_base(arm, saved):
    """The guess the fit also starts from: the arm straight ahead (yaw 0, level, on the table) at x 0 and
    y +-NOMINAL_HALF_SPACING (the arms ~500 mm apart, pink on +y), whatever the saved base says."""
    side = math.copysign(1.0, saved["y"]) if abs(saved.get("y", 0.0)) > 0.05 else (1.0 if "pink" in arm else -1.0)
    return {"x": 0.0, "y": side * NOMINAL_HALF_SPACING, "yaw_deg": 0.0, "z": 0.0, "roll_deg": 0.0, "pitch_deg": 0.0}


# ---------------------------------------------------------------------------------------------- the poses
# in the model (the seen points near it are matched to it) but not fitted: the moving jaw's angle comes from the
# gripper's 0-100 reading, whose calibration this fit does not check; a jaw drawn a few degrees off would pull on
# wrist_flex
UNFITTED_LINKS = ("moving_jaw_so101_v1_link",)
SEEN_LINKS = ("wrist_link", "gripper_link", "moving_jaw_so101_v1_link")   # must be in the picture at every pose


def visible_check(camera_to_table, intrinsics, kin, base, margin_px=15, share=0.9):
    """A function q -> whether the camera sees the arm's far end at q (SEEN_LINKS: the wrist and the gripper,
    `share` of their points inside the picture). The ZED over the table does not see the base, the shoulder and the
    upper arm of either arm; the wrist and the gripper in many poses carry the fit."""
    fx, fy, cx, cy = intrinsics
    w, h = 2 * cx, 2 * cy
    T = np.asarray(camera_to_table, float)
    links = [k for k, name in enumerate(kin.links) if name in SEEN_LINKS]
    mask = np.isin(kin.link_of, links)

    def visible(q):
        pts = to_table(base, kin.points(q)[mask])
        cam = (pts - T[:3, 3]) @ T[:3, :3]
        z = cam[:, 2]
        if np.any(z < 0.1):
            return False
        u, v = fx * cam[:, 0] / z + cx, fy * cam[:, 1] / z + cy
        inside = (u > margin_px) & (u < w - margin_px) & (v > margin_px) & (v < h - margin_px)
        return float(np.mean(inside)) >= share

    return visible


def candidate_poses(roll_deg):
    g = POSE_GRID
    return [[pan, lift, elbow, wf, roll_deg] for pan in g["shoulder_pan"] for lift in g["shoulder_lift"]
            for elbow in g["elbow_flex"] for wf in g["wrist_flex"]]


def farthest_poses(poses_deg, n, first=(0.0, -20.0, 40.0, -20.0)):
    """The n most different poses (farthest-point sampling on the joint angles, pan weighed less)."""
    if len(poses_deg) <= n:
        return list(poses_deg)
    f = np.array([[q[0] / 40.0, q[1] / 20.0, q[2] / 20.0, q[3] / 30.0] for q in poses_deg])
    start = int(np.argmin(np.linalg.norm(f - np.array(first) / np.array([40.0, 20.0, 20.0, 30.0]), axis=1)))
    chosen = [start]
    d = np.linalg.norm(f - f[start], axis=1)
    while len(chosen) < n:
        k = int(np.argmax(d))
        chosen.append(k)
        d = np.minimum(d, np.linalg.norm(f - f[k], axis=1))
    return [poses_deg[k] for k in chosen]


def roll_into_range(robot, arm, roll_range):
    """The planner locks the wrist roll at the angle the arm reads, so a roll outside the URDF's limits (e.g. turned
    past -157 deg in teleop) makes every plan fail. Then turn only the wrist roll to the home roll first, in place
    (the other joints held where they are)."""
    from core import arms as arm_config
    from hardware.arm import follow_path, read_joints_rad

    q = read_joints_rad(robot)
    lower, upper = roll_range
    if lower <= q[4] <= upper:
        return
    target = [*q[:4], math.radians(arm_config.HOME_DEG[4])]
    print(f"{arm}: wrist roll {math.degrees(q[4]):.1f} deg is outside the planner's {math.degrees(lower):.0f} .. "
          f"{math.degrees(upper):.0f} deg: turning only the wrist to {arm_config.HOME_DEG[4]:.0f} deg first")
    follow_path(robot, [q, target], None, precise=False)


def plan_route(arm, start_q, n=N_POSES, others=None, visible=None, seed=0, world=None):
    """[(pose q rad, path from the previous pose)] then the path home is the last entry's (home q, path): the
    fit's poses for `arm`, each free of collisions (the table with FIT_CLEARANCE, `others`: {arm: q rad} standing
    still, the arm itself) and seen (`visible`), in a short visiting order; the moves checked as the games' are."""
    from core import arms as arm_config
    from planning.pick_planner import add_other_arm
    from planning.sim import World

    start_q = [float(v) for v in start_q]
    # the wrist roll stays where the arm reads it (the planner locks it at the start's value: a pose at exactly the
    # home roll, -90 deg, is refused when the arm reads -89.97)
    home = [math.radians(v) for v in arm_config.HOME_DEG[:4]] + [start_q[4]]
    if world is None:
        world = World([], home, gui=False, clearance=FIT_CLEARANCE, arm=arm,
                      calibration_path=arm_config.follower_calibration(arm))
    to_arm = arm_config.arm_from_table(arm)
    for other, q in (others or {}).items():
        add_other_arm(world, to_arm, other, q)
    world.set_start(start_q)
    checker = world.checker
    roll = math.degrees(start_q[4])
    free = []
    checker.check_self_collision = True                  # the poses themselves: the arm clear of itself too
    try:
        for q_deg in candidate_poses(roll):
            q = [math.radians(v) for v in q_deg]
            if checker.state_is_collision_free(q) and (visible is None or visible(q)):
                free.append(q_deg)
    finally:                                             # the moves as the games plan them (home itself is folded
        checker.check_self_collision = False             # within the self-collision margin)
    chosen = farthest_poses(free, n)
    # visiting order: nearest next (joint space), from the start
    order, left, at = [], [np.radians(q) for q in chosen], np.array(start_q)
    while left:
        k = int(np.argmin([np.max(np.abs(q[:4] - at[:4])) for q in left]))
        at = left.pop(k)
        order.append(list(at))
    route, at = [], start_q
    for q in order + [home]:
        world.set_start(at)
        if checker.edge_is_collision_free(at, q, free_states=[at]):
            path = [list(at), list(q)]
        else:
            try:
                found = world.find_path(q, seed=seed)    # RRTConnectResult (its .path), or None: no path
                path = None if found is None else found.path
            except ValueError as error:                  # e.g. outside the joint limits: this pose left out
                print(f"  {arm}: no path to a fit pose ({error})")
                path = None
            if not path:
                if q is home:
                    raise RuntimeError(f"{arm}: no free path home from the last fit pose")
                continue                                  # this pose left out
            path = [list(map(float, s)) for s in path]
        route.append((list(q), path))
        at = q
    return route, len(free)


# ---------------------------------------------------------------------------------------------- the fit
@dataclass
class View:
    q: np.ndarray            # the joint angles as read (offsets applied) [rad]
    gripper: float           # 0-100
    seen: np.ndarray         # the ZED's points on the arm (TABLE) n x 3


# theta: x, y, z [m], yaw, roll, pitch [deg] of the base, then the three joint offsets' changes [deg] (analysis only)
BASE_KEYS = ("x", "y", "z", "yaw_deg", "roll_deg", "pitch_deg")


def _theta(base, offsets=(0.0, 0.0, 0.0)):
    return np.array([float(base.get(k, 0.0)) for k in BASE_KEYS] + list(offsets), float)


def _params_to(theta):
    base = {k: float(v) for k, v in zip(BASE_KEYS, theta[:6])}
    dq = np.zeros(5)
    dq[list(FIT_INDEX)] = np.radians(theta[6:9])
    return base, dq


def _correspond(kin, views, theta, gate):
    base, dq = _params_to(theta)
    out = []
    for v in views:
        model = to_table(base, kin.points(v.q + dq, v.gripper))
        d, i = nearest(model, v.seen)
        keep = (d < gate) & ~kin.unfitted[i]           # points nearest the moving jaw: left out (see UNFITTED_LINKS)
        out.append((v, i[keep], v.seen[keep]))
    return out


def _residuals(theta, kin, corr, point_weight=0.1):
    base, dq = _params_to(theta)
    Rb, tb = base_matrix(base), base_origin(base)
    res = []
    for v, idx, seen in corr:
        if not len(idx):
            continue
        R, t = kin.frames(v.q + dq, v.gripper)
        L = kin.link_of[idx]
        p = np.einsum("nij,nj->ni", R[L], kin.local[idx]) + t[L]
        n = np.einsum("nij,nj->ni", R[L], kin.normals[idx])
        p, n = p @ Rb.T + tb, n @ Rb.T
        diff = p - seen
        res.append(np.einsum("ni,ni->n", diff, n))
        res.append(point_weight * diff.ravel())
    return np.concatenate(res) if res else np.zeros(1)


def _rms(kin, views, theta, cap=0.03):
    base, dq = _params_to(theta)
    d = np.concatenate([nearest(to_table(base, kin.points(v.q + dq, v.gripper)), v.seen)[0] for v in views])
    within = d[d < cap]
    return (float(np.sqrt(np.mean(within ** 2))) if len(within) else float("nan")), float(np.mean(d < 0.02))


def _coarse_base(kin, views, base):
    """The best base x, y, yaw on a grid around `base` (its z, roll, pitch and the offsets as they are): a wrong
    start can sit in another valley. COARSE: a coarse grid, then a fine one around its best. Returns (score, base)."""
    few = views[:: max(1, len(views) // 8)]
    few = [View(v.q, v.gripper, v.seen[np.linspace(0, len(v.seen) - 1, min(len(v.seen), 500)).astype(int)])
           for v in few]
    trees = [_tree(kin.points(v.q, v.gripper)) for v in few]     # the model in the BASE frame, built once

    def score(b):
        R, t = base_matrix(b), base_origin(b)
        d = np.concatenate([tree.query((v.seen - t) @ R)[0] for tree, v in zip(trees, few)])
        return float(np.mean(np.minimum(d, 0.03) ** 2))

    best = (score(base), dict(base))
    for step, span, ystep, yspan in COARSE:
        centre = dict(best[1])
        for dyaw in np.arange(-yspan, yspan + 1e-9, ystep):
            for dx in np.arange(-span, span + 1e-9, step):
                for dy in np.arange(-span, span + 1e-9, step):
                    b = {**centre, "x": centre["x"] + dx, "y": centre["y"] + dy, "yaw_deg": centre["yaw_deg"] + dyaw}
                    sc = score(b)
                    if sc < best[0]:
                        best = (sc, b)
    return best


def _icp(kin, views, theta, free, gates=GATES, rounds=8, start=None):
    from scipy.optimize import least_squares

    theta = np.array(theta, float)
    start = theta.copy() if start is None else np.asarray(start, float)
    lo, hi = start - FIT_RANGE, start + FIT_RANGE
    free = np.asarray(free, bool)
    for gate in gates:
        for _ in range(rounds):
            corr = _correspond(kin, views, theta, gate)
            if sum(len(i) for _, i, _ in corr) < 100:
                break

            def f(x, corr=corr):
                full = theta.copy()
                full[free] = x
                return _residuals(full, kin, corr)

            def jac(x, corr=corr):
                # forward differences with steps the forward kinematics can resolve: PyBullet may compute the
                # links in single precision, where scipy's default step (~1e-6 rad) is lost in the rounding
                r0, steps = f(x), JAC_STEP[free]
                cols = []
                for k, h in enumerate(steps):
                    x2 = np.array(x, float)
                    x2[k] = x2[k] + h if x2[k] + h <= hi[free][k] else x2[k] - h
                    cols.append((f(x2) - r0) / (x2[k] - x[k]))
                return np.column_stack(cols)

            r = least_squares(f, theta[free], jac=jac, loss="huber", f_scale=HUBER, bounds=(lo[free], hi[free]),
                              x_scale=X_SCALE[free], max_nfev=20)
            new = theta.copy()
            new[free] = r.x
            moved = np.abs(new - theta) / np.array([0.001] * 3 + [0.05] * 6)
            theta = new
            if np.max(moved) < 0.1:                     # under 0.1 mm / 0.005 deg
                break
    return theta


def fit_arm(kin, views, base, fit_offsets=False, starts=()):
    """The base that puts the model on the seen points, all poses at once: x, y, z and yaw always; roll and pitch only
    when the fit finds a tilt of at least TILT_MIN_DEG that the even and the odd poses agree on (TILT_AGREE_DEG),
    else level (0). Starts from `base` and each of `starts` (e.g. nominal_base), the best on the coarse grid.
    fit_offsets (analysis only): the joint offsets' changes too.
    Returns {base, offsets_deg, spread {x, y, z [mm], yaw_deg, roll_deg, pitch_deg: half the even-odd difference},
    repeatable (the halves within HALVES_MM / HALVES_DEG), tilt (kept or not), rms_before, rms_after, share, theta,
    start (which start won)}."""
    views = [View(np.asarray(v.q, float), float(v.gripper),
                  v.seen[np.linspace(0, len(v.seen) - 1, min(len(v.seen), PER_VIEW)).astype(int)])
             for v in views if len(v.seen)]
    theta0 = _theta(base)
    before, _ = _rms(kin, views, theta0)
    tried = [(*_coarse_base(kin, views, b), name) for b, name in [(base, "the saved base"),
                                                                    *[(b, "the nominal guess") for b in starts]]]
    score, coarse, won = min(tried, key=lambda t: t[0])
    theta_c = _theta(coarse)
    xyzyaw = [True] * 4 + [False, False] + [fit_offsets] * 3
    tilted = [True] * 6 + [fit_offsets] * 3
    level = _icp(kin, views, theta_c, xyzyaw, start=theta_c)
    tilt = _icp(kin, views, level, tilted, start=theta_c)

    def halves(free, theta):
        """Each half of the poses fitted on its own from the coarse start (not from the full fit: that would make
        them agree by construction)."""
        return [_icp(kin, views[k::2], theta_c, free, gates=GATES[-2:], rounds=5, start=theta_c) for k in (0, 1)]

    def spread_of(h):
        diff = np.abs(h[0] - h[1]) / 2
        return {"x": 1000 * diff[0], "y": 1000 * diff[1], "z": 1000 * diff[2], "yaw_deg": diff[3],
                "roll_deg": diff[4], "pitch_deg": diff[5]}

    spread, kept = {}, False
    if len(views) >= 8:
        spread = spread_of(halves(tilted, tilt))
        kept = (max(abs(tilt[4]), abs(tilt[5])) >= TILT_MIN_DEG
                and max(spread["roll_deg"], spread["pitch_deg"]) <= TILT_AGREE_DEG)
        if not kept:
            spread = spread_of(halves(xyzyaw, level))
    theta = tilt if kept else level
    repeatable = bool(spread) and max(spread["x"], spread["y"], spread["z"]) <= HALVES_MM \
        and spread["yaw_deg"] <= HALVES_DEG
    after, share = _rms(kin, views, theta)
    new_base, _ = _params_to(theta)
    return {"base": new_base, "offsets_deg": {j: float(theta[6 + k]) for k, j in enumerate(FIT_JOINTS)},
            "spread": spread, "repeatable": repeatable, "tilt": kept, "tilt_found": (float(tilt[4]), float(tilt[5])),
            "rms_before": before, "rms_after": after, "share": share, "theta": theta, "start": won}


def seen_points(cloud, camera_to_table, base, other=None, stride=2):
    """The ZED's points (TABLE) over the table near this arm's base, not near the other arm (its model points)."""
    pts = np.asarray(cloud, np.float32)[::stride, ::stride, :3].reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    pts = pts @ camera_to_table[:3, :3].T + camera_to_table[:3, 3]
    keep = (pts[:, 2] > ABOVE_TABLE) & (pts[:, 2] < 0.6)
    keep &= np.hypot(pts[:, 0] - base["x"], pts[:, 1] - base["y"]) < NEAR_BASE
    pts = pts[keep]
    if other is not None and len(pts):
        d, _ = nearest(other, pts)
        pts = pts[d > OTHER_ARM]
    return pts.astype(float)


# ---------------------------------------------------------------------------------------------- the windows
def draw(frame, intrinsics, camera_to_table, before, after, path):
    import cv2

    from calibration.calibrate import project_table_points

    out = frame.copy()
    for pts, colour in ((before, (40, 40, 230)), (after, (40, 200, 40))):
        uv = project_table_points(camera_to_table, intrinsics, pts)
        for u, v in uv[::3]:
            if 0 <= u < out.shape[1] and 0 <= v < out.shape[0]:
                cv2.circle(out, (int(u), int(v)), 1, colour, -1)
    cv2.putText(out, "red: the model before, green: with the fitted base", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), out)


RED, GREEN, YELLOW = (40, 40, 230), (40, 200, 40), (0, 220, 255)


class Live:
    """The fit's window: the ZED's picture with points drawn on it."""

    def __init__(self, zed, intrinsics, camera_to_table):
        import cv2
        import pyzed.sl as sl

        self.zed, self.K, self.T, self.sl = zed, intrinsics, camera_to_table, sl
        self.image, self.rt = sl.Mat(), sl.RuntimeParameters()
        self.window = "arm fit (the camera; red: the model at the old base)"
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(self.window, 1280, 720)

    def frame(self):
        import cv2

        if self.zed.grab(self.rt) != self.sl.ERROR_CODE.SUCCESS:
            return None
        self.zed.retrieve_image(self.image, self.sl.VIEW.LEFT)
        return cv2.cvtColor(self.image.get_data(), cv2.COLOR_BGRA2BGR)

    def show(self, frame, layers, text, wait=1):
        """layers: [(TABLE points n x 3, BGR colour)]; wait: ms (0: until a key)."""
        import cv2

        from calibration.calibrate import project_table_points

        if frame is None:
            return
        out = frame.copy()
        for pts, colour in layers:
            if pts is None or not len(pts):
                continue
            uv = project_table_points(self.T, self.K, np.asarray(pts)[:: max(1, len(pts) // 4000)])
            for u, v in uv:
                if 0 <= u < out.shape[1] and 0 <= v < out.shape[0]:
                    cv2.circle(out, (int(u), int(v)), 1, colour, -1)
        cv2.putText(out, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(self.window, out)
        cv2.waitKey(wait)


def moving(robot, path, live, model, base, text, **motion):
    """follow_path in a thread while the window shows the live picture with the model at the arm's measured joints
    (red: where the old base puts it: off the arm = the base or an offset is off)."""
    import threading

    from hardware.arm import follow_path, joints_from_observation, robot_arm

    if live is None:
        return follow_path(robot, path, None, **motion)
    arm = robot_arm(robot)
    q0, g0 = joints_from_observation(robot.get_observation(), arm)
    state = {"q": q0, "gripper": g0}

    def feedback(obs):
        state["q"], state["gripper"] = joints_from_observation(obs, arm)

    thread = threading.Thread(target=follow_path, args=(robot, path, None), kwargs={**motion,
                              "feedback_callback": feedback}, daemon=True)
    thread.start()
    while thread.is_alive():
        live.show(live.frame(), [(to_table(base, model.points(state["q"], state["gripper"])), RED)], text)
    thread.join()


def report(arm, base, result):
    new, sp = result["base"], result.get("spread") or {}

    def line(key, unit, scale, fmt):
        old_v, new_v = scale * base.get(key, 0.0), scale * new.get(key, 0.0)
        agree = f", halves +-{sp[key]:.2f}" if key in sp else ""
        return f"  {key:9s} {old_v:{fmt}} -> {new_v:{fmt}} {unit} ({new_v - old_v:+.1f}{agree})"

    print(f"{arm}: the base (started from {result.get('start', 'the saved base')}; the joint offsets as they are)")
    for key, unit, scale in (("x", "mm", 1000), ("y", "mm", 1000), ("z", "mm", 1000)):
        print(line(key, unit, scale, "+8.1f"))
    for key in ("yaw_deg", "roll_deg", "pitch_deg"):
        print(line(key, "deg", 1.0, "+8.2f"))
    roll, pitch = result.get("tilt_found", (0.0, 0.0))
    print(f"  tilt: {'KEPT' if result.get('tilt') else 'not kept (level)'} (found roll {roll:+.2f}, pitch {pitch:+.2f} "
          f"deg; kept when one is >= {TILT_MIN_DEG} and the halves agree within {TILT_AGREE_DEG})")
    print(f"  the model's distance from the points {1000 * result['rms_before']:.1f} -> "
          f"{1000 * result['rms_after']:.1f} mm RMS, {100 * result['share']:.0f} % within 2 cm")
    if sp and not result.get("repeatable"):
        print(f"  WARNING: the even and the odd poses disagree by more than {HALVES_MM:.0f} mm / {HALVES_DEG} deg: "
              f"check the yellow points lie on the arm only (camera calibration, light, cables), then run it again")


def report_pair(fitted):
    """Both arms fitted: how far apart their bases are (the guess: 500 mm) and how they are turned to each other."""
    if len(fitted) != 2:
        return
    (a, ba), (b, bb) = fitted.items()
    d = math.dist((ba["x"], ba["y"], ba.get("z", 0.0)), (bb["x"], bb["y"], bb.get("z", 0.0)))
    print(f"\n{a} - {b}: bases {1000 * d:.1f} mm apart (measured ~{2000 * NOMINAL_HALF_SPACING:.0f}), yaw "
          f"{ba['yaw_deg'] - bb['yaw_deg']:+.2f} deg, height {1000 * (ba.get('z', 0.0) - bb.get('z', 0.0)):+.1f} mm "
          f"apart: a check of the camera and both fits (nothing is forced to it)")


# ---------------------------------------------------------------------------------------------- the command
def views_file(arm):
    from core.paths import OUTPUTS

    return OUTPUTS / "calibrate" / f"arm_fit_{arm}_views.npz"


def save_views(arm, views, base):
    """What a fit saw (each pose's joints, gripper and seen points, and the base it started from), so it can be
    fitted again without moving the arm (fit --from-views)."""
    path = views_file(arm)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, q=np.array([v.q for v in views]), gripper=np.array([v.gripper for v in views]),
                        counts=np.array([len(v.seen) for v in views]),
                        seen=np.vstack([v.seen for v in views]) if views else np.zeros((0, 3)),
                        base=np.array([base.get(k, 0.0) for k in BASE_KEYS]))
    return path


def load_views(arm):
    data = np.load(views_file(arm))
    seen = np.split(data["seen"], np.cumsum(data["counts"])[:-1])
    return ([View(q, float(g), s) for q, g, s in zip(data["q"], data["gripper"], seen)],
            {k: float(v) for k, v in zip(BASE_KEYS, data["base"])})


def decide(arm, base, result, args, fitted):
    """Print the result; a fit better than before goes into fitted {arm: result} (saved later, all the arms with
    ONE question: save_fitted)."""
    report(arm, base, result)
    if not result["rms_after"] < result["rms_before"]:
        print(f"{arm}: the fit is not better than before: not saved")
        return
    fitted[arm] = result


def save_fitted(fitted, args):
    """After ALL the arms: the bases' check against each other, then ONE question, then every fitted base saved
    (calibration/bases.yaml). A fit that is not repeatable is named in the question, and never saved with --yes."""
    from calibration.calibrate import store_base

    report_pair({arm: result["base"] for arm, result in fitted.items()})
    if not fitted:
        print("\nnothing to save")
        return
    shaky = [arm for arm, result in fitted.items() if not result["repeatable"]]
    if args.yes:
        for arm in shaky:
            print(f"{arm}: NOT repeatable (above): not saved")
        keep = [arm for arm in fitted if arm not in shaky]
    else:
        note = f" ({' and '.join(shaky)} NOT repeatable: see above)" if shaky else ""
        keep = list(fitted) if input(f"\nSave the fitted base of {' and '.join(fitted)}{note} "
                                     f"(calibration/bases.yaml)? [y/N] ").strip().lower() == "y" else []
        if not keep:
            print("not saved")
    for arm in keep:
        store_base(arm, fitted[arm]["base"])


def refit(args):
    """fit --from-views: each arm fitted again from what its last fit saw (outputs/calibrate/arm_fit_<arm>_views.npz),
    no arm, no camera: e.g. after the fit itself changed."""
    import sys

    from calibration.calibrate import ROOT

    sys.path.insert(0, str(ROOT))
    from core import arms as arm_config

    arms = list(arm_config.followers()) if args.arm in (None, "both", "all") else [args.arm]
    kin, fitted = ArmKinematics(), {}
    for arm in arms:
        if not views_file(arm).is_file():
            print(f"{arm}: no {views_file(arm)} (run the fit with the arm first)")
            continue
        views, _ = load_views(arm)
        base = arm_config.base(arm)
        print(f"{arm}: fitting again from {len(views)} saved poses ...")
        decide(arm, base, fit_arm(kin, views, base, starts=[nominal_base(arm, base)]), args, fitted)
    save_fitted(fitted, args)


def fit(args):
    """fit [--arm A | both] [--yes] [--fit-poses N] [--from-views]: each arm's base (x, y, z, yaw; roll and pitch when
    clear: see the module's docstring)."""
    import sys

    if getattr(args, "from_views", False):
        return refit(args)

    from calibration.calibrate import ROOT, camera_to_table, grab, open_zed

    sys.path.insert(0, str(ROOT))
    from core import arms as arm_config
    from core.paths import OUTPUTS
    from hardware.arm import (connect_robot, follow_path, joints_from_observation, park_and_disconnect,
                              read_joints_rad, robot_arm)
    from perception.detection import camera_intrinsics

    T = camera_to_table()
    if T is None:
        raise SystemExit("no camera calibration: python 02_calibrate.py camera tape first")
    arms = list(arm_config.followers()) if args.arm in (None, "both", "all") else [args.arm]
    n_poses = int(getattr(args, "fit_poses", None) or N_POSES)
    zed = open_zed(args.serial)
    kin = ArmKinematics()
    robots, fitted = {}, {}
    try:
        intrinsics = camera_intrinsics(zed)
        for arm in arm_config.followers():
            try:
                robots[arm] = connect_robot(arm)
            except Exception as error:                   # noqa: BLE001 - the other arm may be off: then not left out
                print(f"{arm}: not connected ({str(error).splitlines()[0]})")
        fitted = {}                                      # {arm: its fit}: saved together, after all the arms
        for arm in arms:
            if arm not in robots:
                print(f"{arm}: cannot fit (not connected)")
                continue
            robot = robots[arm]
            base = arm_config.base(arm)
            others = [a for a in robots if a != arm]
            home = [math.radians(v) for v in arm_config.HOME_DEG]
            for other in others:                         # the other arm home and still: its points left out
                follow_path(robots[other], [read_joints_rad(robots[other]), home], None, precise=False)
            other_pts, other_q = None, {}
            for o in others:
                other_q[o] = read_joints_rad(robots[o])
                pts = to_table(fitted[o]["base"] if o in fitted else arm_config.base(o), kin.points(other_q[o]))
                other_pts = pts if other_pts is None else np.vstack([other_pts, pts])
            visible = visible_check(T, intrinsics, kin, base)
            roll_into_range(robot, arm, kin.roll_range)
            route, n_free = plan_route(arm, read_joints_rad(robot), n_poses, others=other_q, visible=visible)
            poses = route[:-1]
            print(f"\n{arm}: {n_free} poses of the grid are free and seen; moving through {len(poses)} "
                  f"(keep clear of it) ...")
            views, frame, last_q, last_g = [], None, None, 50.0
            live = None if args.no_show else Live(zed, intrinsics, T)
            for k, (_, path) in enumerate(poses):
                text = f"{arm}: to pose {k + 1}/{len(poses)} (the model in red at the old base)"
                # the end of the move only roughly (no wait for the last degree: the fit uses the angles the arm
                # REPORTS at the pose, not the ones asked for), then still for SETTLE_S before anything is read
                moving(robot, path, live, kin, base, text, speed=MOVE_SPEED, accel=MOVE_ACCEL, precise=False)
                time.sleep(SETTLE_S)
                q, g = joints_from_observation(robot.get_observation(), robot_arm(robot))
                frame, cloud, *_ = grab(zed, frames=3)
                seen = seen_points(cloud, T, base, other_pts)
                views.append(View(np.array(q), g, seen))
                last_q, last_g = q, g
                print(f"  pose {k + 1}: {len(seen)} points seen")
                if live is not None:                     # what it took: the depth points (yellow) and the model
                    live.show(frame, [(to_table(base, kin.points(q, g)), RED), (seen, YELLOW)],
                              f"{arm}: pose {k + 1}/{len(poses)}: {len(seen)} points seen (yellow)", wait=300)
            moving(robot, route[-1][1], live, kin, base, f"{arm}: home", speed=MOVE_SPEED, accel=MOVE_ACCEL,
                   precise=False)
            if sum(len(v.seen) for v in views) < MIN_POINTS:
                print(f"{arm}: too few points seen (is the depth working? the arm in the camera's view?)")
                continue
            print(f"  the poses seen: {save_views(arm, views, base)} (fit --from-views fits them again)")
            print(f"{arm}: fitting (from the saved base and from the guess: straight, the arms "
                  f"{2000 * NOMINAL_HALF_SPACING:.0f} mm apart) ...")
            result = fit_arm(kin, views, base, starts=[nominal_base(arm, base)])
            new = result["base"]
            path = OUTPUTS / "calibrate" / f"arm_fit_{arm}.jpg"
            _, dq = _params_to(result["theta"])
            draw(frame, intrinsics, T, to_table(base, kin.points(last_q, last_g)),
                 to_table(new, kin.points(np.array(last_q) + dq, last_g)), path)
            if live is not None:                         # the result on the last pose's picture, for a few seconds
                live.show(frame, [(to_table(base, kin.points(last_q, last_g)), RED), (views[-1].seen, YELLOW),
                                  (to_table(new, kin.points(np.array(last_q) + dq, last_g)), GREEN)],
                          f"{arm}: red = before, green = fitted ({1000 * result['rms_before']:.0f} -> "
                          f"{1000 * result['rms_after']:.0f} mm RMS)", wait=4000)
            print(f"  picture: {path} (red: before, green: fitted, the arm at the last pose)")
            decide(arm, base, result, args, fitted)
        save_fitted(fitted, args)                        # both arms done: one question, then both saved
    finally:
        for robot in robots.values():
            try:
                park_and_disconnect(robot, park=False, release=False)
            except Exception:                            # noqa: BLE001
                pass
        zed.close()
