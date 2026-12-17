#!/usr/bin/env python3
"""THE HARD-STOP METHOD: the joint offsets from each joint's mechanical end stops, and the check that a motor
calibration really reached them.

    cd calibration
    python hard_stops.py            check every follower's <arm>/motors.yaml against the model's stops
    python hard_stops.py --sweep    find the model's stops again (after the URDF or a part's mesh changed): ~10 s

How it works
- LeRobot's motor calibration (calibrate.py step 1) records the raw encoder at both end stops of every joint
  (range_min / range_max in <arm>/motors.yaml): each joint is pushed by hand until its parts touch.
- The same stops are found in the model: each joint is swept until the URDF's real STL meshes collide (the meshes'
  surfaces sampled every 1.2 mm with their normals; a point more than 0.8 mm inside the other part is a contact;
  NOT PyBullet's convex hulls, which fill in the very gaps the stops are in; the servo in its bracket, within 16 mm
  of the joint's axis, always overlaps and is left out). The other joints at 0; for each joint only its own parts
  (the parts it moves against the parts it is mounted on). Saved in hard_stops.yaml.
- In degrees mode LeRobot's 0 is the MIDDLE of the recorded range, so a joint's offset (true angle = LeRobot reading
  + offset, <arm>/joint_offsets.yaml) is the middle of its two model stops: the same for every arm calibrated to its
  stops. The CHECK is the span: the recorded range must span the model's stops within a few degrees. A span
  several degrees short means a stop was not reached in calibrate.py step 1: do that arm's step 1 again (else
  its 0 moves and its motor limits cut the joint's travel).
- wrist_roll: LeRobot keeps it as a full turn (0..4095) and drops its stops; its zero comes from the calibration's
  middle pose, so its offset differs per arm: calibrate.py step 2 reads its stops on the robot (hard_stops.yaml's
  wrist_roll stops are the model's side of that).
- shoulder_pan: the real pan turns ~5 deg past the model's stops on both arms (checked); a pan offset also turns the
  arm exactly like the base's yaw, which calibrate.py step 4 fits, so it is not set from here.
- gripper: read 0-100 by LeRobot, not degrees: only its span is checked.

Results of 2026-11-26 (David's calibration, pink 03:48 and blue 03:58), spans encoder / model [deg]:
                  pink            blue
  shoulder_lift   211.0 / 212.7   213.8 / 212.7      offset -2.25 (both)
  elbow_flex      198.2 / 195.0   194.5 / 195.0      offset -6.92 (both)
  wrist_flex      207.0 / 210.6   213.7 / 210.6      offset -1.64 (both)
  wrist_roll      338.8 / 340.4   337.2 / 340.4      offset +4.12 pink, +0.95 blue (stops read on the robot)
  gripper         134.9 / 136.2   137.1 / 136.2
  shoulder_pan    240.8 / 235.8   241.1 / 235.8
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent                       # <repo>/calibration
GAME = HERE.parent / "Game_01_Round_01_02_03"
sys.path.insert(0, str(GAME / "src"))

STOPS_FILE = HERE / "hard_stops.yaml"
ARMS = ("follower_pink", "follower_blue")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
OFFSET_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")   # their offset is the middle of the stops
SPAN_WARN = 6.0          # [deg] a span this far from the model's: a stop not reached (or the model is off there)

SPACING = 0.0012         # surface sample spacing [m]
PEN = 0.0008             # a point this far inside the other part is penetrating [m]
NEAR = 0.005             # ... within this of that part's surface (thin walls: the nearest face only) [m]
MIN_NEW = 8              # this many penetrating points (more than at the start) = contact
R_AXIS = 0.016           # points this close to the swept joint's axis are left out (the servo in its bracket) [m]
# each joint: (the parts it is mounted on, the parts it moves)
PARTS = {
    "shoulder_pan":  (["base_link"], ["shoulder_link"]),
    "shoulder_lift": (["base_link", "shoulder_link"], ["upper_arm_link"]),
    "elbow_flex":    (["shoulder_link", "upper_arm_link"], ["lower_arm_link"]),
    "wrist_flex":    (["upper_arm_link", "lower_arm_link"], ["wrist_link", "gripper_link", "moving_jaw_so101_v1_link"]),
    "wrist_roll":    (["lower_arm_link", "wrist_link"], ["gripper_link", "moving_jaw_so101_v1_link"]),
    "gripper":       (["gripper_link"], ["moving_jaw_so101_v1_link"]),
}


# ---------------------------------------------------------------------------------------------- the model's stops
def sweep_all():
    """{joint: (low, high)} [deg]: each joint swept from a free start both ways until its parts touch."""
    import pybullet as p
    from scipy.spatial import cKDTree

    from calibration.arm_fit import link_surfaces
    from core.paths import URDF

    surf = link_surfaces(URDF, spacing=SPACING)
    c = p.connect(p.DIRECT)
    body = p.loadURDF(str(URDF), useFixedBase=True, physicsClientId=c)
    info = [p.getJointInfo(body, i, physicsClientId=c) for i in range(p.getNumJoints(body, physicsClientId=c))]
    jidx = {i[1].decode(): i[0] for i in info}
    lidx = {i[12].decode(): i[0] for i in info}

    def frame(link):
        i = lidx.get(link, -1)
        if i < 0:
            pos, orn = p.getBasePositionAndOrientation(body, physicsClientId=c)
        else:
            s = p.getLinkState(body, i, computeForwardKinematics=True, physicsClientId=c)
            pos, orn = s[4], s[5]
        return np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3), np.array(pos)

    def world(links, q):
        for name, value in q.items():
            p.resetJointState(body, jidx[name], math.radians(value), physicsClientId=c)
        pts, nrm = [], []
        for link in links:
            R, t = frame(link)
            pts.append(surf[link][0] @ R.T + t)
            nrm.append(surf[link][1] @ R.T)
        return np.vstack(pts), np.vstack(nrm)

    def inside(A, B, NB, tree):
        d, i = tree.query(A, distance_upper_bound=NEAR)
        ok = np.isfinite(d)
        idx = np.where(ok)[0]
        s = np.einsum("ij,ij->i", A[idx] - B[i[ok]], NB[i[ok]])
        return set(idx[s < -PEN].tolist())

    def far(P, joint):
        s = p.getLinkState(body, jidx[joint], computeForwardKinematics=True, physicsClientId=c)
        axis = np.array(p.getMatrixFromQuaternion(s[5])).reshape(3, 3) @ np.array(info[jidx[joint]][13])
        v = P - np.array(s[4])
        return np.linalg.norm(v - np.outer(v @ axis, axis), axis=1) > R_AXIS

    def contacts(fixed, moving, q, joint):
        F, NF = world(fixed, q)
        M, NM = world(moving, q)
        a, b = inside(M, F, NF, cKDTree(F)), inside(F, M, NM, cKDTree(M))
        fa, fb = far(M, joint), far(F, joint)
        return {k for k in a if fa[k]}, {k for k in b if fb[k]}

    out = {}
    for joint in JOINTS:
        fixed, moving = PARTS[joint]
        q = {j: 0.0 for j in JOINTS}
        start = 30.0 if joint == "gripper" else 0.0
        q[joint] = start
        base_a, base_b = contacts(fixed, moving, q, joint)
        def hit(ang, fixed=fixed, moving=moving, q=q, joint=joint, base_a=base_a, base_b=base_b):
            a, b = contacts(fixed, moving, {**q, joint: ang}, joint)
            return len(a - base_a) + len(b - base_b) >= MIN_NEW

        ends = []
        for sign in (-1, 1):
            last, found = start, None
            for k in range(1, 401):                      # 0.5 deg steps, up to 200 deg
                ang = start + sign * 0.5 * k
                if hit(ang):
                    lo, hi = last, ang
                    while abs(hi - lo) > 0.05:           # to 0.05 deg
                        mid = (lo + hi) / 2
                        lo, hi = (lo, mid) if hit(mid) else (mid, hi)
                    found = round(hi, 2)
                    break
                last = ang
            ends.append(found)
        out[joint] = ends
        print(f"  {joint:14s} stops {ends[0]} .. {ends[1]} deg", flush=True)
    p.disconnect(c)
    return out


def load_stops():
    if not STOPS_FILE.is_file():
        print("no hard_stops.yaml yet: finding the model's stops (~10 s) ...")
        save_stops(sweep_all())
    return yaml.safe_load(STOPS_FILE.read_text())["stops_deg"]


def save_stops(stops):
    lines = ["# Each joint's mechanical end stops in the URDF (Game_01_Round_01_02_03/models/robot/so101/robot.urdf) [deg],",
             "# found by calibration/hard_stops.py --sweep (the real meshes collide; the other joints at 0). The joint",
             "# offsets (<arm>/joint_offsets.yaml) of lift, elbow and wrist_flex are the middle of their stops; the",
             "# wrist_roll's are matched to the stops read on the robot (calibrate.py step 2).", "",
             "stops_deg:"]
    lines += [f"  {j}: [{lo}, {hi}]" for j, (lo, hi) in stops.items()]
    STOPS_FILE.write_text("\n".join(lines) + "\n")
    print(f"saved {STOPS_FILE}")


# ---------------------------------------------------------------------------------------------- the check
def check(stops, arms=ARMS):
    ok = True
    for arm in arms:
        motors_file = HERE / arm / "motors.yaml"
        if not motors_file.is_file():
            print(f"\n{arm}: no {motors_file.name}")
            continue
        cal = yaml.safe_load(motors_file.read_text())
        offsets = (yaml.safe_load((HERE / arm / "joint_offsets.yaml").read_text()) or {}).get("joint_offsets_deg", {}) \
            if (HERE / arm / "joint_offsets.yaml").is_file() else {}
        print(f"\n{arm} ({motors_file.relative_to(HERE.parent)}): spans [deg], recorded / model")
        for j in JOINTS:
            lo, hi = stops[j]
            model = hi - lo
            if j == "wrist_roll":
                print(f"  {j:14s} kept by LeRobot as a full turn: its stops are read by calibrate.py step 2 "
                      f"(offset saved {offsets.get(j, 0.0):+.2f})")
                continue
            span = (cal[j]["range_max"] - cal[j]["range_min"]) * 360 / 4095
            flag = ""
            if abs(span - model) > SPAN_WARN:
                flag = "  <-- A STOP NOT REACHED? (calibrate.py step 1 again for this arm)" if span < model else \
                    "  <-- wider than the model"
                ok = ok and span >= model
            line = f"  {j:14s} {span:6.1f} / {model:6.1f} ({span - model:+5.1f})"
            if j in OFFSET_JOINTS:
                off_lo, off_hi = lo + span / 2, hi - span / 2
                mid = (lo + hi) / 2
                line += (f"   offset {mid:+.2f} (from each stop {off_lo:+.2f} / {off_hi:+.2f}; "
                         f"saved {offsets.get(j, 0.0):+.2f})")
            print(line + flag)
    print("\nAll spans as the model's: the motor calibrations reached the stops." if ok else
          "\nA span is short: that arm's motor calibration did not reach a stop.")
    return ok


def main():
    if "--sweep" in sys.argv[1:]:
        save_stops(sweep_all())
    check(load_stops())


if __name__ == "__main__":
    main()
