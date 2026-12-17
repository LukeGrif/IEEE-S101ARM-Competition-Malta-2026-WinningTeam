#!/usr/bin/env python3
"""STEP 4: WHERE EACH ARM STANDS, from its fixed fingertip touched on marks along the tape. No camera, no sag.

    cd calibration
    python touch.py                         # both arms, one after the other, then ONE question to save
    python touch.py --arm follower_blue     # one arm
    python touch.py --point 0.45,0.10       # an extra mark to touch (TABLE x,y [m]; repeat it for more)
    python touch.py --from ../Game_01_Round_01_02_03/outputs/calibrate/touch_follower_pink.yaml   # fit saved touches
    python touch.py --no-view               # the terminal only, no PyBullet window

WHY THIS WAY. The motor calibration and the hard-stop joint offsets make each arm's model match the real arm
(<arm>/motors.yaml, <arm>/joint_offsets.yaml); the tape step makes the TABLE frame (camera.yaml: the table plane from
the ZED's depth, the tape for x, y and the turn). The only thing left is where each arm stands on that table. The arm
is LIMP and its fingertip RESTS on the table at each mark, so the table carries the arm: no joint is loaded, nothing
sags. The joints then say where the fingertip is in the arm's own frame, the mark says where it is on the table, and
a few marks fix the base: x, y, the turn (yaw) and the height, and its roll and pitch when the touches show a clear
tilt (an arm clamped down hard on its rear edge leans): then it shows both fits and asks (--tilt keeps a tilt,
--level never). Because the arm is limp and resting, a tilt the touches show is the base's own, not sag. Game 1's
planner puts its table, its table check and the bins on the tilted plane (planning/sim.py table_plane).

THE MARKS are on the tape's INSIDE edge (the edge towards the middle of the table), measured with a ruler from an
inside corner, e.g. "near edge, 35 cm from the near-left inside corner" (near = the edge nearest the arms; left = the
pink arm's side, seen from behind the arms). Mark them on the tape with a pen before you start. Each arm gets about
7 of them spread over what it reaches (an L: its own side edge and the near edge), two of them near the middle that
BOTH arms touch (a check that the two bases agree). The tape's size is camera.yaml's "tape" (what step 3 fitted).

HOW, per arm: it goes limp, the gripper too (HOLD THE ARM; keep the moving jaw out of the way). For each mark:
  - put the END of the FIXED finger on the mark, the middle of the finger's end over the mark's centre;
  - the gripper as near vertical as the arm lets you (it may lean up to ~30 deg far out: the lowest part of the
    finger's end is what counts, the program works it out);
  - press lightly so the tip sits on the table, hold the arm still, Enter. (s + Enter skips the mark, r + Enter
    takes the last one again, q + Enter ends this arm.)
After the last mark (the arm still limp) each mark's error after a quick fit is shown, a bad one marked: type the
numbers of the marks to touch again (e.g. 3 5) and only those are taken again, as often as needed; Enter goes on.
The terminal shows live where the model puts the tip compared with the mark (with the base as it is saved now: a
guide only, it can be centimetres off before the fit). The PyBullet window shows the table, the tape, the marks
(yellow: this one; green: done) and the arm as its motors read it.

HOW MANY: 2 marks are the minimum (x, y, yaw, height), but nothing would show a bad touch. With 7 spread over ~30 cm
a touch off by 1.5 mm moves the base ~0.6 mm and its turn ~0.2 deg; more than ~8 adds little. A fit is good when
every mark is within 5 mm after it (rms <= 2.5 mm), the tip heights agree within ~3 mm, and leaving any one mark out
moves the base by < 1 mm. A mark far off: touched badly (take it again) or measured badly on the tape.

Writes calibration/bases.yaml (and Game 1's config/arms.yaml); every game reads it. Commit it afterwards. Each arm's
touches are kept in Game_01_Round_01_02_03/outputs/calibrate/touch_<arm>.yaml (fit again with --from).
"""
import argparse
import math
import queue
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent                       # <repo>/calibration
GAME = HERE.parent / "Game_01_Round_01_02_03"                 # the model, the arms' code
sys.path.insert(0, str(GAME / "src"))

ARMS = ("follower_pink", "follower_blue")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
STEP = 0.05               # [m] the marks every 5 cm along the tape's inside edge, from its inside corners
REACH = (0.12, 0.33)      # [m] from the shoulder pan axis: where a fixed-finger touch can be made (the model: up to
                          # 0.29 with the gripper within 10 deg of vertical, 0.35 within 30 deg)
MARKS = 7                 # marks per arm
SHARED = 2                # ... of which this many near the middle, touched by both arms
FINGER_BELOW = -0.07      # [m] gripper_link z: the fixed finger is the part of its mesh below this
CONTACT_BAND = 0.0005     # [m] the finger's vertices this close to its lowest point make the contact patch
STILL_DEG = 0.5           # a recorded touch: no joint moved more than this over its readings
ASK = input               # the questions (with the arms: the key thread's lines, set in main)
GOOD_RMS_MM, GOOD_MAX_MM, GOOD_DZ_MM, GOOD_LOO_MM = 2.5, 5.0, 3.0, 1.0
OUT = GAME / "outputs" / "calibrate"


# ---------------------------------------------------------------------------------------------- the table and marks
def tape():
    """camera.yaml's tape (what step 3 fitted): size (across along y, forward along x), near (x of its near edge),
    width, side ("in": size and near to the tape's OUTER edge)."""
    t = (yaml.safe_load((HERE / "camera.yaml").read_text()) or {}).get("tape") or {}
    return {"size": tuple(t.get("size", (0.8, 0.5))), "near": float(t.get("near", 0.06)),
            "width": float(t.get("width", 0.018)), "side": t.get("side", "in")}


def inside_edge(t):
    """The tape's inside edge (TABLE x0, x1 of the near / far edge, y of the left / right edge) [m]."""
    across, depth = t["size"]
    if t["side"] == "in":                       # size and near measured to the tape's outer edge
        x0, x1, half = t["near"] + t["width"], t["near"] + depth - t["width"], across / 2 - t["width"]
    else:                                       # ... to its inner edge
        x0, x1, half = t["near"], t["near"] + depth, across / 2
    return x0, x1, half


def all_marks(t):
    """Every mark along the inside edge, every STEP from an inside corner: [(name, (x, y))]. The near edge is measured
    from the near-LEFT inside corner (one ruler for both arms); the side edges from their near inside corner."""
    x0, x1, half = inside_edge(t)
    out = [("near-left inside corner", (x0, half)), ("near-right inside corner", (x0, -half))]
    for k in range(1, int(2 * half / STEP + 1e-9) + 1):
        d = k * STEP
        if d < 2 * half - 1e-9:
            out.append((f"near edge, {100 * d:.0f} cm from the near-left inside corner", (x0, half - d)))
    for k in range(1, int((x1 - x0) / STEP + 1e-9) + 1):
        d = k * STEP
        if d < x1 - x0 - 1e-9:
            out.append((f"left edge, {100 * d:.0f} cm from the near-left inside corner", (x0 + d, half)))
            out.append((f"right edge, {100 * d:.0f} cm from the near-right inside corner", (x0 + d, -half)))
    return out


def pan_axis(base, model):
    """The arm's shoulder pan axis on the table (TABLE x, y) for a base {x, y, yaw_deg}."""
    a = math.radians(base["yaw_deg"])
    off = model.pan_xy
    return np.array([base["x"] + math.cos(a) * off[0] - math.sin(a) * off[1],
                     base["y"] + math.sin(a) * off[0] + math.cos(a) * off[1]])


def marks_for(arm, base, model, t, extra=(), count=MARKS, shared=SHARED):
    """The marks this arm touches, the same pattern on both arms (mirrored): its own inside corner; its own side edge
    at 10 cm, at the middle of what it reaches there and at the farthest it reaches (10 / 20 / 25 cm); on the near
    edge the `shared` marks nearest the table's middle (both arms touch them) and one between them and its corner.
    Only marks within REACH of its pan axis. More than that (count > 7): the rest spread out (each the farthest from
    those taken). Then `extra` (--point). In the order round the arm, from its own side edge inwards."""
    axis = pan_axis(base, model)
    near = [(n, np.array(xy)) for n, xy in all_marks(t) if REACH[0] <= np.linalg.norm(np.array(xy) - axis) <= REACH[1]]
    if not near:
        raise SystemExit(f"{arm}: no mark on the tape within {REACH[0]}-{REACH[1]} m of its shoulder: is the tape "
                         f"(camera.yaml) or its base (bases.yaml) far from where they should be? Give --point x,y")
    side_name = "left" if base["y"] >= 0 else "right"
    names = [n for n, _ in near]
    taken = []

    def add(i):
        if i is not None and i not in taken:
            taken.append(i)

    add(next((i for i, n in enumerate(names) if n == f"near-{side_name} inside corner"), None))
    edge = sorted((i for i, n in enumerate(names) if n.startswith(f"{side_name} edge")
                   and float(n.split(",")[1].split()[0]) >= 10), key=lambda i: near[i][1][0])
    if edge:                                   # 10 cm, the middle, the farthest it reaches along its side edge
        for i in (edge[0], edge[len(edge) // 2], edge[-1]):
            add(i)
    front = [i for i, n in enumerate(names) if n.startswith("near edge")]
    middle = sorted(front, key=lambda i: abs(near[i][1][1]))[:shared]
    for i in middle:
        add(i)
    corner_y = (1.0 if side_name == "left" else -1.0) * inside_edge(t)[2]
    if middle:                                 # one between its corner and the middle ones
        goal = (corner_y + min((near[i][1][1] for i in middle), key=lambda y: abs(y - corner_y))) / 2
        add(min((i for i in front if i not in taken), key=lambda i: abs(near[i][1][1] - goal), default=None))
    rest = [i for i in range(len(near)) if i not in taken]
    while rest and len(taken) < count:
        far = max(rest, key=lambda i: min(np.linalg.norm(near[i][1] - near[k][1]) for k in taken))
        taken.append(far)
        rest.remove(far)
    chosen = [near[i] for i in taken] + [(f"extra point {i + 1}", np.array(p, float)) for i, p in enumerate(extra)]
    # round the arm, from its own side edge inwards along the near edge
    side = 1.0 if base["y"] >= 0 else -1.0
    return sorted(chosen, key=lambda m: -side * math.atan2(m[1][1] - axis[1], m[1][0] - axis[0]))


# ---------------------------------------------------------------------------------------------- the model
class Fingertip:
    """Forward kinematics of Game 1's URDF (the model the planners use): where the FIXED finger touches the table, in
    the arm's own base frame, for the joint angles as the arm reads them (motors.yaml + joint_offsets.yaml)."""

    def __init__(self):
        import pybullet as p

        from core.paths import URDF
        from hardware import gripper as jaw

        self.p, self.urdf = p, URDF
        self.client = p.connect(p.DIRECT)
        self.body = p.loadURDF(str(URDF), useFixedBase=True, physicsClientId=self.client)
        infos = [p.getJointInfo(self.body, i, physicsClientId=self.client)
                 for i in range(p.getNumJoints(self.body, physicsClientId=self.client))]
        self.joint = {i[1].decode(): i[0] for i in infos}
        self.link = {i[12].decode(): i[0] for i in infos}
        # the fixed finger: the CAD mesh of the gripper body (it carries the fixed finger), its part below FINGER_BELOW
        link = next(l for l in ET.parse(URDF).getroot().findall("link") if l.get("name") == "gripper_link")
        visual = next(v for v in link.findall("visual") if jaw.FIXED_JAW_MESH in v.find("geometry/mesh").get("filename"))
        R, t = jaw._origin(visual)
        v = jaw._stl_vertices(URDF.parent / visual.find("geometry/mesh").get("filename"))
        v = np.unique(np.round((v / (1000.0 if np.ptp(v[:, 2]) > 1.0 else 1.0)) @ R.T + t, 6), axis=0)
        self.finger = v[v[:, 2] < FINGER_BELOW]
        self.set([0.0] * 5)
        self.pan_xy = np.array(p.getLinkState(self.body, self.link["shoulder_link"], computeForwardKinematics=True,
                                              physicsClientId=self.client)[4][:2])

    def set(self, q):
        for name, value in zip(JOINTS, q):
            self.p.resetJointState(self.body, self.joint[name], float(value), physicsClientId=self.client)

    def touch(self, q):
        """(contact point xyz [m], the gripper's lean from vertical [deg]) in the arm's base frame for joints q [rad]:
        the middle of the fixed finger's lowest part (its vertices within CONTACT_BAND of its lowest point: its whole
        end when the gripper is vertical, the edge it rests on when it leans)."""
        p = self.p
        self.set(q)
        pos, orn = p.getLinkState(self.body, self.link["gripper_link"], computeForwardKinematics=True,
                                  physicsClientId=self.client)[4:6]
        R = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        w = self.finger @ R.T + np.asarray(pos)
        low = w[w[:, 2] <= w[:, 2].min() + CONTACT_BAND]
        lean = math.degrees(math.acos(float(np.clip(-R[:, 2] @ [0.0, 0.0, -1.0], -1.0, 1.0))))
        return low.mean(axis=0), lean


# ---------------------------------------------------------------------------------------------- the fit
def base_rotation(base):
    """3 x 3: the arm's base frame turned into TABLE: R = Rz(yaw) Ry(pitch) Rx(roll), as core/arms.py has it."""
    y, p, r = (math.radians(float(base.get(k, 0.0))) for k in ("yaw_deg", "pitch_deg", "roll_deg"))
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    return rz @ ry @ rx


def to_table(base, xyz):
    """A point of the arm's base frame in the TABLE frame, for a base {x, y, yaw_deg, z[, roll_deg, pitch_deg]}."""
    return np.array([base["x"], base["y"], base.get("z", 0.0)]) + base_rotation(base) @ np.asarray(xyz, float)


def fit_base(tips, marks, tilt=False):
    """The base that puts the tips (arm frame, n x 3) on the marks (TABLE x, y; z = 0 on the table).
    Level (tilt False): x, y and the turn by least squares (2-D Procrustes), the height from the mean tip height.
    tilt True: roll and pitch too, all at once (3-D least squares, Kabsch): needs 3+ marks not on one line."""
    tips, marks = np.asarray(tips, float), np.asarray(marks, float)[:, :2]
    if tilt and len(tips) >= 3:
        Q = np.column_stack([marks, np.zeros(len(marks))])
        pc, qc = tips.mean(axis=0), Q.mean(axis=0)
        U, _, Vt = np.linalg.svd((tips - pc).T @ (Q - qc))
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
        t = qc - R @ pc
        return {"x": float(t[0]), "y": float(t[1]), "z": float(t[2]),
                "yaw_deg": math.degrees(math.atan2(R[1, 0], R[0, 0])),
                "pitch_deg": math.degrees(math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))),
                "roll_deg": math.degrees(math.atan2(R[2, 1], R[2, 2]))}
    a, b = tips[:, :2] - tips[:, :2].mean(axis=0), marks - marks.mean(axis=0)
    yaw = math.atan2(float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()), float((a * b).sum()))
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    xy = marks.mean(axis=0) - R @ tips[:, :2].mean(axis=0)
    return {"x": float(xy[0]), "y": float(xy[1]), "yaw_deg": math.degrees(yaw), "z": -float(tips[:, 2].mean()),
            "roll_deg": 0.0, "pitch_deg": 0.0}


TILT_CLEAR_DEG = 0.3       # a tilt the touches show is offered when roll or pitch is at least this ...
TILT_GAIN_MM = 1.0         # ... and it brings the tip heights' spread down by at least this


def both_fits(arm, names, tips, marks, leans, choice=None):
    """The level fit, and when the touches show a clear tilt (TILT_CLEAR_DEG, and the tilted fit's tip heights
    agree TILT_GAIN_MM better) the tilted one too; choice True / False (--tilt / --level) or None: ask. The touches
    are made limp, the tip resting on the table: a tilt they show is the base's own (clamping, a table not flat
    under it), not sag. Returns (base, good) of the one chosen."""
    level = report(arm, names, tips, marks, leans)
    if choice is False or len(tips) < 4:
        return level
    tipped = fit_base(tips, marks, tilt=True)
    spread = lambda b: float(np.ptp([to_table(b, t)[2] for t in np.asarray(tips, float)])) * 1000
    clear = max(abs(tipped["pitch_deg"]), abs(tipped["roll_deg"])) >= TILT_CLEAR_DEG
    gain = spread(level[0]) - spread(tipped)
    if choice is None and not (clear and gain >= TILT_GAIN_MM):
        print(f"  no clear tilt (the touches show pitch {tipped['pitch_deg']:+.2f}, roll {tipped['roll_deg']:+.2f} deg): "
              "level")
        return level
    print(f"\n  {arm} with the tilt the touches show (pitch {tipped['pitch_deg']:+.2f} deg: + = its front lower; roll "
          f"{tipped['roll_deg']:+.2f} deg); tip heights spread {spread(level[0]):.1f} mm level, {spread(tipped):.1f} mm tilted:")
    tilted = report(arm, names, tips, marks, leans, tilt=True)
    if choice is None:
        answer = ASK(f"  Keep {arm}'s tilt (pitch {tipped['pitch_deg']:+.2f}, roll {tipped['roll_deg']:+.2f} deg)? "
                     "[y/N] ").strip().lower()
        if answer != "y":
            print("  level kept")
            return level
    return tilted


def report(arm, names, tips, marks, leans, tilt=False):
    """The fit (level, or with tilt: roll and pitch too) and its checks, printed. Returns (base, good)."""
    tips, marks = np.asarray(tips, float), np.asarray(marks, float)
    base = fit_base(tips, marks, tilt)
    on_table = np.array([to_table(base, t) for t in tips])
    err = 1000 * (on_table[:, :2] - marks[:, :2])
    dist = np.linalg.norm(err, axis=1)
    dz = 1000 * on_table[:, 2]
    print(f"\n{arm}: {len(tips)} touches")
    for n, e, d, h, l in zip(names, err, dist, dz, leans):
        print(f"  {n:58s} off by {d:4.1f} mm (x {e[0]:+5.1f} y {e[1]:+5.1f})  height {h:+5.1f} mm  lean {l:4.0f} deg"
              + ("   <- take it again?" if d > GOOD_MAX_MM else ""))
    rms = float(np.sqrt(np.mean(dist ** 2)))
    loo = 0.0
    if len(tips) >= 4:                         # leave each mark out: how far does the base move?
        for i in range(len(tips)):
            keep = np.arange(len(tips)) != i
            b = fit_base(tips[keep], marks[keep], tilt)
            loo = max(loo, 1000 * math.hypot(b["x"] - base["x"], b["y"] - base["y"]))
    plane = ""
    if len(tips) >= 3 and not tilt:            # the tilt the tip heights show (the level fit does not apply it)
        A = np.column_stack([np.ones(len(tips)), tips[:, 0], tips[:, 1]])
        coef = np.linalg.lstsq(A, tips[:, 2], rcond=None)[0]
        plane = (f"; as a plane the tip heights rise {300 * coef[1]:+.1f} mm per 30 cm forward and "
                 f"{300 * coef[2]:+.1f} mm per 30 cm to the arm's left (NOT applied)")
    print(f"  base: x {1000 * base['x']:+.1f} mm, y {1000 * base['y']:+.1f} mm, yaw {base['yaw_deg']:+.2f} deg, "
          f"height {1000 * base['z']:+.1f} mm, " + (f"pitch {base['pitch_deg']:+.2f} deg, roll {base['roll_deg']:+.2f} "
                                                    f"deg (TILTED: fitted)" if tilt else "level"))
    print(f"  after the fit: {rms:.1f} mm rms, worst {dist.max():.1f} mm; tip heights spread "
          f"{np.ptp(dz):.1f} mm{plane}")
    if len(tips) >= 4:
        print(f"  leaving any one mark out moves the base by at most {loo:.1f} mm")
    good = (len(tips) >= 3 and rms <= GOOD_RMS_MM and dist.max() <= GOOD_MAX_MM and np.ptp(dz) <= 2 * GOOD_DZ_MM
            and (len(tips) < 4 or loo <= GOOD_LOO_MM))
    if len(tips) < 3:
        print("  too few touches to check anything: touch at least 3 (7 is better)")
    elif not good:
        print("  NOT GOOD: take the marks marked again, check they are measured right on the tape, and that the "
              "fingertip sat ON the table (the tip heights)")
    if abs(1000 * base["z"]) > 5:
        print(f"  the height is {1000 * base['z']:+.1f} mm: the arm's base is not on the table as the model has it "
              "(something under it?), or the tips did not touch the table")
    return base, good


# ---------------------------------------------------------------------------------------------- the window
class View:
    """PyBullet window: the table, the tape, the marks and the arm as its motors read it (where the base is saved
    now). A guide only: nothing in it is used for the fit."""

    def __init__(self, base, marks, t, urdf):
        import pybullet as p

        self.p = p
        self.c = p.connect(p.GUI)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.c)
        box = lambda half, pos, rgba: p.createMultiBody(
            0, -1, p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba, physicsClientId=self.c),
            basePosition=pos, physicsClientId=self.c)
        box([0.6, 0.7, 0.01], [0.3, 0.0, -0.01], [0.85, 0.85, 0.82, 1])           # the table, its top at z = 0
        x0, x1, half = inside_edge(t)
        w = t["width"]
        for pos, size in (([x0 - w / 2, 0, 0.0005], [w / 2, half + w, 0.0005]),
                          ([x1 + w / 2, 0, 0.0005], [w / 2, half + w, 0.0005]),
                          ([(x0 + x1) / 2, half + w / 2, 0.0005], [(x1 - x0) / 2 + w, w / 2, 0.0005]),
                          ([(x0 + x1) / 2, -half - w / 2, 0.0005], [(x1 - x0) / 2 + w, w / 2, 0.0005])):
            box(size, pos, [0.05, 0.05, 0.05, 1])                                 # the tape
        self.balls = []
        for _, xy in marks:
            shape = p.createVisualShape(p.GEOM_SPHERE, radius=0.005, rgbaColor=[0.9, 0.2, 0.2, 1],
                                        physicsClientId=self.c)
            self.balls.append(p.createMultiBody(0, -1, shape, basePosition=[xy[0], xy[1], 0.005],
                                                physicsClientId=self.c))
        self.robot = p.loadURDF(str(urdf), [base["x"], base["y"], base.get("z", 0.0)],
                                p.getQuaternionFromEuler([0, 0, math.radians(base["yaw_deg"])]), useFixedBase=True,
                                physicsClientId=self.c)
        n = p.getNumJoints(self.robot, physicsClientId=self.c)
        self.joint = {p.getJointInfo(self.robot, i, physicsClientId=self.c)[1].decode(): i for i in range(n)}
        p.resetDebugVisualizerCamera(0.9, -90 + base["yaw_deg"], -45, [0.3, base["y"] / 2, 0.0], physicsClientId=self.c)

    def show(self, q, current, done):
        p = self.p
        for name, value in zip(JOINTS, q):
            p.resetJointState(self.robot, self.joint[name], float(value), physicsClientId=self.c)
        for i, ball in enumerate(self.balls):
            rgba = [0.1, 0.8, 0.2, 1] if i in done else [1.0, 0.85, 0.0, 1] if i == current else [0.9, 0.2, 0.2, 1]
            p.changeVisualShape(ball, -1, rgbaColor=rgba, physicsClientId=self.c)

    def close(self):
        try:
            self.p.disconnect(physicsClientId=self.c)
        except Exception:                                      # noqa: BLE001
            pass


# ---------------------------------------------------------------------------------------------- touching
def keys():
    """Lines typed in the terminal, from a thread (the main loop keeps showing the tip live)."""
    lines = queue.Queue()

    def read():
        while True:
            try:
                lines.put(input().strip().lower())
            except EOFError:
                lines.put("q")
                return

    threading.Thread(target=read, daemon=True).start()
    return lines


def limp(robot):
    """The whole arm limp, the gripper too (only the FIXED finger's tip counts; keep the moving jaw out of the way)."""
    robot.bus.disable_torque()


def read_still(robot, readings=10):
    """The joints [rad] as the arm reads them, the median of `readings` reads; None when the arm moved meanwhile."""
    from hardware.arm import read_joints_rad

    q = np.array([read_joints_rad(robot) for _ in range(readings)])
    if np.degrees(np.ptp(q, axis=0)).max() > STILL_DEG:
        return None
    return np.median(q, axis=0)


def check_touches(touched, model):
    """After an arm's touches, before it is let go: each mark's error after a quick fit, so a bad touch can be taken
    again at once. touched: {mark index: (name, xy, q)}. Returns {mark index: (xy error mm, height off mm, bad)};
    {} with fewer than 3. The height is off the plane the touches make (a tilted base does not make it bad)."""
    if len(touched) < 3:
        return {}
    keys = sorted(touched)
    tips = np.array([model.touch(touched[k][2])[0] for k in keys])
    xys = np.array([touched[k][1] for k in keys])
    base = fit_base(tips, xys, tilt=len(keys) >= 4)
    out = {}
    for k, tip, xy in zip(keys, tips, xys):
        at = to_table(base, tip)
        d, h = 1000 * float(np.linalg.norm(at[:2] - xy)), 1000 * float(at[2])
        out[k] = (d, h, d > GOOD_MAX_MM or abs(h) > GOOD_DZ_MM)
    return out


def touch_arm(arm, base, marks, model, lines, view_on):
    """The touches of one arm: [(mark name, mark xy, joints rad)]. After the last mark, while the arm is still limp
    and connected, each mark's error after a quick fit is shown and any of them can be touched again (their numbers),
    as often as needed; Enter goes on."""
    from hardware.arm import connect_robot, read_joints_rad

    print(f"\n=== {arm}: {len(marks)} marks. Mark them on the tape now if they are not yet: ===")
    half = inside_edge(tape())[2]
    for i, (name, xy) in enumerate(marks):
        also = (f" = {100 * (half + xy[1]):.1f} cm from the near-right inside corner" if name.startswith("near edge")
                else "")
        print(f"  {i + 1}. {name}{also}   (TABLE x {100 * xy[0]:.1f}, y {100 * xy[1]:+.1f} cm)")
    print(f"\nHOLD {arm}, then Enter: it goes LIMP, the gripper too. q + Enter: skip this arm.")
    if lines.get() == "q":
        return []
    robot = connect_robot(arm)
    view = None
    touched, order = {}, []                    # mark index -> (name, xy, q); the order they were recorded in

    def take(todo):
        """Touch the marks `todo` (indices) in turn. Returns False when q ended the arm."""
        pos = 0
        while pos < len(todo):
            i = todo[pos]
            name, xy = marks[i]
            print(f"\nmark {i + 1} ({pos + 1}/{len(todo)}): {name}. The FIXED finger's end on the mark, the arm "
                  "still, Enter (s skip, r take the last one again, q end this arm)")
            while True:
                q = np.asarray(read_joints_rad(robot), float)
                tip, lean = model.touch(q)
                at = to_table(base, tip)
                if view is not None:
                    view.show(q, i, set(touched))
                off = 1000 * (at[:2] - xy)
                print(f"\r   tip {np.linalg.norm(off):5.0f} mm from the mark (x {off[0]:+5.0f} y {off[1]:+5.0f})  "
                      f"height {1000 * at[2]:+5.0f} mm  lean {lean:3.0f} deg   ", end="", flush=True)
                try:
                    key = lines.get(timeout=0.1)
                except queue.Empty:
                    continue
                print()
                break
            if key == "q":
                return False
            if key == "s":
                pos += 1
                continue
            if key == "r":
                if order:
                    last = order.pop()
                    touched.pop(last, None)
                    if last in todo[:pos]:
                        pos = todo.index(last)
                    else:                              # recorded in an earlier pass: take it again now
                        todo = todo[:pos] + [last] + todo[pos:]
                    print(f"   mark {last + 1} ({marks[last][0]}): taken out, touch it again")
                continue
            q = read_still(robot)
            if q is None:
                print("   the arm moved while it was read: hold it still, Enter again")
                continue
            tip, lean = model.touch(q)
            touched[i] = (name, xy, q)
            if i in order:
                order.remove(i)
            order.append(i)
            print(f"   recorded (the model's tip at arm x {1000 * tip[0]:+.1f} y {1000 * tip[1]:+.1f} "
                  f"z {1000 * tip[2]:+.1f} mm, lean {lean:.0f} deg)")
            pos += 1
        return True

    try:
        limp(robot)
        if view_on:
            try:
                view = View(base, marks, tape(), model.urdf)
            except Exception as error:                         # noqa: BLE001
                print(f"(no PyBullet window: {str(error).splitlines()[0][:80]}; the terminal only)")
        going = take(list(range(len(marks))))
        while going:                                           # the arm still limp: take any bad touch again
            errors = check_touches(touched, model)
            if errors:
                print(f"\n{arm}, each mark after a quick fit (the arm is still limp):")
            else:
                print(f"\n{arm}: only {len(touched)} marks touched: at least 3 are needed for a fit")
            for k in sorted(errors):
                d, h, bad = errors[k]
                print(f"  {k + 1:2d}. {marks[k][0]:58s} off by {d:4.1f} mm, height {h:+5.1f} mm"
                      + ("   <- BAD: touch it again?" if bad else ""))
            missing = [k + 1 for k in range(len(marks)) if k not in touched]
            if missing:
                print("  not touched: " + ", ".join(map(str, missing)))
            print("Enter = done with this arm | the numbers of the marks to touch again (e.g. 3 5): ", end="", flush=True)
            reply = lines.get().replace(",", " ").split()
            redo = [int(v) - 1 for v in reply if v.isdigit() and 1 <= int(v) <= len(marks)]
            if not redo:
                break
            going = take(redo)
    finally:
        if view is not None:
            view.close()
        try:
            robot.bus.disable_torque()
            if hasattr(robot.config, "disable_torque_on_disconnect"):
                robot.config.disable_torque_on_disconnect = True
            robot.disconnect()
        except Exception:                                      # noqa: BLE001
            pass
        print(f"{arm} is limp: lay it down.")
    return [touched[k] for k in sorted(touched)]


def save_touches(arm, touched):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"touch_{arm}.yaml"
    data = {"arm": arm, "date": time.strftime("%Y-%m-%d %H:%M"),
            "touches": [{"mark": n, "table_xy": [round(float(v), 5) for v in xy],
                         "joints_deg": [round(math.degrees(float(v)), 3) for v in q]} for n, xy, q in touched]}
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"  the touches are kept in {path}")


def load_touches(path):
    data = yaml.safe_load(Path(path).read_text())
    return data["arm"], [(t["mark"], np.array(t["table_xy"], float), np.radians(t["joints_deg"]))
                         for t in data["touches"]]


# ---------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="both", choices=["both", *ARMS])
    ap.add_argument("--point", action="append", default=[], metavar="X,Y",
                    help="an extra mark, TABLE x,y [m] (repeat it); e.g. outside the tape, measured from it")
    ap.add_argument("--marks", type=int, default=MARKS, help=f"marks on the tape per arm (default {MARKS})")
    ap.add_argument("--from", dest="files", action="append", default=[], metavar="FILE",
                    help="no arm: fit the touches saved in this file (repeat it for both arms)")
    ap.add_argument("--no-view", action="store_true", help="no PyBullet window")
    ap.add_argument("--yes", action="store_true", help="save without asking when every fit is good")
    tilt = ap.add_mutually_exclusive_group()
    tilt.add_argument("--tilt", dest="tilt", action="store_true", default=None,
                      help="save each base's roll and pitch as the touches show them (default: it asks when they are "
                           "clear)")
    tilt.add_argument("--level", dest="tilt", action="store_false", help="never a tilt (the bases level)")
    args = ap.parse_args(argv)

    from core import arms as arm_config

    model = Fingertip()
    results = {}
    ask = lambda text: input(text)             # (with the arms: the key thread's lines, see below)
    if args.files:
        for path in args.files:
            arm, touched = load_touches(path)
            results[arm] = both_fits(arm, [t[0] for t in touched], [model.touch(t[2])[0] for t in touched],
                                  [t[1] for t in touched], [model.touch(t[2])[1] for t in touched], args.tilt)
    else:
        t = tape()
        x0, x1, half = inside_edge(t)
        print(f"The tape's inside edge (camera.yaml): near edge at x {100 * x0:.1f} cm, far edge at {100 * x1:.1f} cm, "
              f"the sides at y +-{100 * half:.1f} cm. Every mark below is ON that inside edge.")
        extra = [tuple(float(v) for v in p.split(",")) for p in args.point]
        lines = keys()
        ask = lambda text: (print(text, end="", flush=True), lines.get())[1]
        global ASK
        ASK = ask
        for arm in (ARMS if args.arm == "both" else (args.arm,)):
            base = arm_config.base(arm)
            marks = marks_for(arm, base, model, t, extra, count=args.marks)
            touched = touch_arm(arm, base, marks, model, lines, not args.no_view)
            if not touched:
                print(f"{arm}: no touches, not changed")
                continue
            save_touches(arm, touched)
            results[arm] = both_fits(arm, [m[0] for m in touched], [model.touch(m[2])[0] for m in touched],
                                  [m[1] for m in touched], [model.touch(m[2])[1] for m in touched], args.tilt)
    if not results:
        return
    if len(results) == 2:
        a, b = (results[arm][0] for arm in ARMS)
        print(f"\nthe two bases: {1000 * math.hypot(a['x'] - b['x'], a['y'] - b['y']):.1f} mm apart (mounted at 500), "
              f"turned {a['yaw_deg'] - b['yaw_deg']:+.2f} deg to each other, heights {1000 * (a['z'] - b['z']):+.1f} mm apart")
    all_good = all(good for _, good in results.values())
    question = ("Save " + " and ".join(results) + " to calibration/bases.yaml? "
                + ("[Y/n] " if all_good else "(a fit is NOT good) [y/N] "))
    reply = "y" if args.yes and all_good else (ask(question).strip().lower() or ("y" if all_good else "n"))
    if reply != "y":
        print("not saved")
        return
    from calibration.calibrate import store_base

    for arm, (base, _) in results.items():
        store_base(arm, {"x": base["x"], "y": base["y"], "yaw_deg": base["yaw_deg"], "z": base["z"],
                         "roll_deg": base.get("roll_deg", 0.0), "pitch_deg": base.get("pitch_deg", 0.0)})
    print("Saved. Commit calibration/ and push it, so every computer has it.")


if __name__ == "__main__":
    main()
