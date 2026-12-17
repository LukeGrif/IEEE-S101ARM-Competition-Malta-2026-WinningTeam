"""Record and replay the left arm's two sweeps."""
import math
from contextlib import nullcontext

from core import config
from core.paths import arm_calibration_dir


ARM = "follower_pink"
POSES = {
    "a_start": "Area A start",
    "a_end": "Area A end",
    "middle": "Raised middle pose clear of both piles",
    "b_start": "Area B start",
    "b_end": "Area B end",
}
HOME_SETTLE_SECONDS = 3.0
CYCLE = ("a_start", "a_end", "home", "b_start", "b_end", "home")
ENDPOINTS = ("a_start", "a_end", "b_start", "b_end")


def pose_file():
    return arm_calibration_dir(ARM) / "game3_sweep_poses.yaml"


def parse_poses(data, names=ENDPOINTS):
    result = {}
    for name in names:
        try:
            joints, gripper = data[name]["joints_deg"], float(data[name]["gripper"])
            if not isinstance(joints, list) or len(joints) != 5:
                raise ValueError
            angles = tuple(math.radians(float(angle)) for angle in joints)
            if not all(math.isfinite(q) for q in angles) or not 0 <= gripper <= 100:
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid or missing {POSES[name]} in {pose_file()}") from exc
        result[name] = (angles, gripper)
    return result


def load_poses():
    path = pose_file()
    data = config.load(path, required=False)
    if data is None:
        raise ValueError(f"No left-arm sweep poses at {path}. Run Game_03/run.py --record-sweep first.")
    return parse_poses(data)


def record(*, only_middle=False):
    from hardware.arm import connect_robot, read_joints_rad

    path = pose_file()
    poses = config.load_copy(path, required=False) if only_middle else {}
    if only_middle and poses is None:
        raise ValueError(f"No saved sweep at {path}. Record the four endpoints with --record-sweep first.")
    names = ("middle",) if only_middle else ENDPOINTS

    input("Support the left (Pink) arm, then press Enter to connect and release torque. ")
    robot = connect_robot(ARM)
    try:
        robot.bus.disable_torque()
        if only_middle:
            print("Torque off. Teach the middle pose raised above both piles.")
        else:
            print("Torque off. Teach both endpoints of each sweep at sweep height.")
        for name in names:
            label = POSES[name]
            input(f"Move to {label}, set the gripper, then press Enter. ")
            joints = [round(math.degrees(q), 3) for q in read_joints_rad(robot)]
            gripper = round(float(robot.get_observation()["gripper.pos"]), 2)
            poses[name] = {"joints_deg": joints, "gripper": gripper}
            print(f"  {label}: {joints}, gripper {gripper:.2f}", flush=True)
        input("Rest the arm on its stand, then press Enter to save and disconnect. ")
        parse_poses(poses, (*ENDPOINTS, "middle") if only_middle else ENDPOINTS)
        config.save(path, poses, comment="Game 3 left-arm sweep poses in corrected joint degrees.")
        print(f"Saved {path}", flush=True)
    finally:
        print("Disconnecting with the arm limp. Keep it supported.", flush=True)
        robot.disconnect()


def replay(robot, poses, cycles, stop, report, settings, *, home_motion, cycle_slot=nullcontext):
    from hardware.arm import HOME_Q, follow_path, read_joints_rad

    sweep_motion = {"speed": float(settings.get("speed", 40.0)), "accel": float(settings.get("accel", 100.0))}

    class SweepCancelled(Exception):
        pass

    def check_stop(_observation=None):
        if stop.is_set():
            raise SweepCancelled

    def move(name):
        check_stop()
        if name == "home":
            report("Left arm returning straight to home")
            joints, gripper, motion, label = HOME_Q, None, home_motion, "home"
        else:
            joints, gripper = poses[name]
            motion, label = sweep_motion, POSES[name]
        while not follow_path(robot, [read_joints_rad(robot), joints], gripper, precise=False,
                              settle_timeout=HOME_SETTLE_SECONDS if name == "home" else None,
                              feedback_callback=check_stop, **motion):
            report(f"Left arm short of {label}; retrying")
            stop.wait(.4)
            check_stop()

    try:
        for count in range(1, cycles + 1):
            with cycle_slot():
                check_stop()
                report(f"Left-arm sweep cycle {count}/{cycles}")
                for name in CYCLE:
                    move(name)
        check_stop()
    except SweepCancelled:
        return False
    report("Pink sweep cycles complete")
    return True
