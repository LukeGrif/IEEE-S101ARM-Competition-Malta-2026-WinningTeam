"""The follower arms: connect (LeRobot SOFollower), read and send joints, follow paths, home and park.

The URDF zero pose matches the calibration midpoint (so101_new_calib), so LeRobot degrees (use_degrees=True) map
directly to URDF joint angles; the fine joint offsets (hardware/joint_offsets.py) are applied on top.
"""
import logging
import math
import time
from pathlib import Path

import numpy as np

from core import arms as arm_config
from core.arms import HOME_DEG, HOME_GRIPPER            # the home pose: config/arms.yaml "home"
from hardware.joint_offsets import correct_joint_position_deg, motor_position_deg

logging.getLogger("lerobot.robots.utils").setLevel(logging.ERROR)


class _NoClampFlood(logging.Filter):
    """LeRobot's "Relative goal position magnitude had to be clamped to be safe" (printed with a dict on EVERY
    command, 50 times a second, e.g. while a gripper is closed on something and its leader asks for more): left out
    of the terminal. It hid the questions asked there (the pour poses' "Enter = SAVE": 2026-11-26)."""

    def filter(self, record):
        try:
            return "had to be clamped to be safe" not in record.getMessage()
        except Exception:                                  # noqa: BLE001 - never break logging
            return True


for _target in (logging.getLogger(), getattr(logging, "lastResort", None)):
    if _target is not None:
        _target.addFilter(_NoClampFlood())

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

HOME_Q = [math.radians(v) for v in HOME_DEG]


def arm_files(arm: str | None) -> tuple[str, Path]:
    """(port, LeRobot calibration file) of an arm by its name (follower_pink, follower_blue), from config/arms.yaml;
    None is the default arm (config/arms.yaml default_arm)."""
    arm = arm or arm_config.default_arm()
    return arm_config.port(arm), arm_config.lerobot_calibration(arm)


def robot_arm(robot) -> str | None:
    """The arm id connect_robot gave this robot (None for the older single-arm setup)."""
    return getattr(robot, "arm_name", None)


def connect_robot(arm: str | None = None, port: str | None = None):
    """Connect a follower: its port and LeRobot calibration from config/arms.yaml (or `port`)."""
    from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

    arm = arm or arm_config.default_arm()
    arm_config.restore_lerobot_calibration(arm)
    configured_port, calib = arm_files(arm)
    port = port or configured_port
    if not calib.is_file():
        raise SystemExit(f"{calib} not found (the LeRobot calibration of {arm}) and no copy of it in "
                         f"config/calibration/{arm}/motors.yaml: calibrate the arm with lerobot-calibrate")
    cfg = SOFollowerRobotConfig(
        port=port,
        id=calib.stem,
        calibration_dir=calib.parent,
        use_degrees=True,
        max_relative_target=15.0,  # deg per command, safety
    )
    robot = SOFollower(cfg)
    robot.connect(calibrate=False)
    robot.arm_name = arm
    robot.start_q = read_joints_rad(robot)      # where it was at the start: park_and_disconnect() returns there
    return robot


def go_home(robot, gripper=HOME_GRIPPER):
    """Move the arm smoothly to the home pose (config/arms.yaml home) with the gripper at HOME_GRIPPER."""
    return follow_path(robot, [read_joints_rad(robot), list(HOME_Q)], gripper)


def park_pose(robot) -> list[float]:
    """Where an arm parks when a script ends: config/arms.yaml "park_deg" of that follower if set (5 joint angles),
    else the home pose (config/arms.yaml home)."""
    arm = robot_arm(robot)
    if arm is not None:
        degrees = arm_config.entry(arm).get("park_deg")
        if degrees:
            return [math.radians(float(v)) for v in degrees]
    return list(HOME_Q)


def on_every_arm(robots, action):
    """Run action(name, robot) for every connected arm AT THE SAME TIME (one thread each: every arm has its own
    serial bus) and wait for all of them; an error in one arm is raised after the others have finished."""
    import threading

    errors = []

    def run(name, robot):
        try:
            action(name, robot)
        except BaseException as error:          # noqa: BLE001 - re-raised below
            errors.append(error)

    threads = [threading.Thread(target=run, args=(name, robot), name=f"{name}-move")
               for name, robot in robots.items() if robot is not None]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]


def park_and_disconnect(robot, park=None, release=None):
    """End of a script: move the arm smoothly to its park pose (see park_pose; the home pose, gripper at
    HOME_GRIPPER), then disconnect. The motors
    keep their torque, so the arm holds that pose instead of dropping onto the table (MOTION["release"] or
    release=True turns the torque off after parking, the old behaviour)."""
    park = MOTION["park"] if park is None else park
    release = MOTION["release"] if release is None else release
    name = robot_arm(robot) or "the arm"
    try:
        if park:
            print(f"{name}: parking ...", flush=True)
            follow_path(robot, [read_joints_rad(robot), park_pose(robot)], HOME_GRIPPER)
    except Exception as error:                       # never leave the bus open because a move failed
        print(f"{name}: could not park ({error})")
    keep = not release and hasattr(getattr(robot, "config", None), "disable_torque_on_disconnect")
    if keep:
        robot.config.disable_torque_on_disconnect = False
    elif not release:
        print(f"{name}: this LeRobot version turns the torque off on disconnect; the arm will go limp")
    robot.disconnect()
    if park:
        print(f"{name}: parked" + (", holding (torque on)" if keep else ", torque off"))


def read_joints_rad(robot) -> list[float]:
    obs = robot.get_observation()
    arm = robot_arm(robot)
    return [math.radians(correct_joint_position_deg(name, obs[f"{name}.pos"], arm)) for name in ARM_JOINTS]


def joints_from_observation(obs, arm) -> tuple[list[float], float]:
    """(joint angles [rad], as read_joints_rad gives them; gripper 0-100) of an observation already read (e.g. the
    feedback_callback of follow_path), without reading the motors again."""
    q = [math.radians(correct_joint_position_deg(name, obs[f"{name}.pos"], arm)) for name in ARM_JOINTS]
    return q, float(obs.get("gripper.pos", 0.0))


def _send(robot, action) -> None:
    """Send an action and remember its arm joints (robot.last_arm_command): closing the gripper then holds the arm at
    what it was last told (with the sag compensation's push), not at where it has sagged to (hardware/gripper.py)."""
    robot.send_action(action)
    try:
        robot.last_arm_command = {k: float(v) for k, v in action.items() if k.endswith(".pos") and k != "gripper.pos"}
    except AttributeError:
        pass


def send_joints(
    robot,
    q,
    gripper=None,
    steps=20,
    dt=0.03,
    tol_deg=3.0,
    gripper_tolerance=5.0,
    timeout=None,
    feedback_callback=None,
    sag=None,
):
    """Interpolates from the current pose to q so the arm moves smoothly. sag: sag compensation on / off (default
    MOTION["sag_comp"]; on, the move counts as done only within MOTION["sag_tol"])."""
    start = np.array(read_joints_rad(robot))
    goal = np.array(q)
    if timeout is None:
        # Pan measured at ~9 deg/s; use 6 deg/s to leave margin.
        timeout = 3.0 + float(np.max(np.abs(np.degrees(goal - start)))) / 6.0
    obs = robot.get_observation()
    g0 = obs["gripper.pos"]
    g1 = g0 if gripper is None else gripper
    for s in np.linspace(0, 1, steps)[1:]:
        cur = start + (goal - start) * s
        action = {
            f"{name}.pos": motor_position_deg(name, math.degrees(value), robot_arm(robot))
            for name, value in zip(ARM_JOINTS, cur)
        }
        action["gripper.pos"] = g0 + (g1 - g0) * s
        _send(robot, action)
        time.sleep(dt)
        if feedback_callback is not None:
            feedback_callback(robot.get_observation())

    # Keep commanding the final goal until the joints get there (gripper may stall on an object).
    final = {
        f"{name}.pos": motor_position_deg(name, math.degrees(value), robot_arm(robot))
        for name, value in zip(ARM_JOINTS, goal)
    }
    final["gripper.pos"] = g1
    # Sag compensation: the motors' position control is too soft to hold the arm fully against gravity (a joint
    # can stay ~3 deg short: 1-2 cm at the gripper, always on the same side). A joint that stays short gets its
    # command moved past the goal by a growing amount (an integral term, at most MOTION["sag_max"] deg) until it
    # sits within MOTION["sag_tol"]; the move then counts as done only that close.
    sag = MOTION.get("sag_comp", False) if sag is None else sag
    if sag:
        tol_deg = min(tol_deg, MOTION["sag_tol"])
    push = {name: 0.0 for name in ARM_JOINTS}
    last = None                                   # the previous reading: only a joint that has stopped is pushed
    t0 = time.time()
    while time.time() - t0 < timeout:
        command = dict(final)
        for name in ARM_JOINTS:
            command[f"{name}.pos"] = final[f"{name}.pos"] + push[name]
        _send(robot, command)
        time.sleep(dt)
        obs = robot.get_observation()
        if feedback_callback is not None:
            feedback_callback(obs)
        signed_errors = {name: final[f"{name}.pos"] - obs[f"{name}.pos"] for name in ARM_JOINTS}
        arm_errors = {name: abs(error) for name, error in signed_errors.items()}
        if sag:
            for name, error in signed_errors.items():
                still = last is not None and abs(obs[f"{name}.pos"] - last[f"{name}.pos"]) < 0.15
                if still and abs(error) > MOTION["sag_tol"] / 2:
                    push[name] = float(np.clip(push[name] + MOTION["sag_gain"] * error,
                                               -MOTION["sag_max"], MOTION["sag_max"]))
            last = obs
        arm_err = max(arm_errors.values())
        grip_err = abs(obs["gripper.pos"] - g1)
        if arm_err <= tol_deg and (gripper is None or grip_err <= gripper_tolerance):
            return True
    error_summary = ", ".join(f"{name}={error:.1f}deg" for name, error in arm_errors.items())
    if gripper is not None:
        error_summary += f", gripper={grip_err:.1f}units"
    print(f"Joint motion timeout after {timeout:.1f}s; remaining errors: {error_summary}")
    return False


# ---------------------------------------------------------------------------------------------- smooth motion
# How follow_path() moves the arm (speeds in deg/s; a call may give its own speed / accel).
MOTION = {"sag_comp": True, "sag_tol": 1.0, "sag_max": 4.0, "sag_gain": 0.15,   # see send_joints
          "speed": 20.0, "accel": 40.0, "profile": "trapezoid", "rate": 50.0, "max_lag": 8.0, "settle_tol": 3.0,
          "park": True, "release": True, "settle_timeout": 3.0}


def motion_profile(length, speed, accel, profile):
    """(duration T, s(t)) moving `length` degrees: s goes 0 -> length with zero speed at both ends."""
    if length <= 0:
        return 0.0, lambda t: 0.0
    if profile == "minjerk":
        # s = L (10 r^3 - 15 r^4 + 6 r^5): peak speed 1.875 L / T, peak acceleration 5.77 L / T^2
        T = max(1.875 * length / speed, math.sqrt(5.7735 * length / accel))
        return T, lambda t: length * (lambda r: 10 * r ** 3 - 15 * r ** 4 + 6 * r ** 5)(min(max(t / T, 0.0), 1.0))
    ta = speed / accel
    if length < speed * ta:                       # too short to reach the top speed: a triangle
        ta = math.sqrt(length / accel)
        speed = accel * ta
    T = 2 * ta + (length - speed * ta) / speed

    def s(t):
        t = min(max(t, 0.0), T)
        if t < ta:
            return 0.5 * accel * t * t
        if t > T - ta:
            return length - 0.5 * accel * (T - t) ** 2
        return 0.5 * accel * ta * ta + speed * (t - ta)
    return T, s


def follow_path(robot, path, gripper=None, *, tol_deg=None, gripper_tolerance=5.0, feedback_callback=None,
                precise=True, **motion) -> bool:
    """Move along a joint path (radians, corrected angles) in one smooth motion: targets are streamed at
    MOTION["rate"] Hz along the whole path with a speed profile (gentle start, top speed, gentle stop), and the
    arm only has to arrive at the end. When the arm falls more than max_lag degrees behind, the path waits for
    it. gripper (0-100) is reached gradually over the move; None keeps it where it is. Returns True when the
    arm arrived (within tol_deg)."""
    settings = {**MOTION, **motion}
    tol_deg = settings["settle_tol"] if tol_deg is None else tol_deg
    points = [np.asarray(q, dtype=float) for q in path]
    if not points:
        return True
    points[0] = np.array(read_joints_rad(robot))           # start from where the arm really is
    lengths = [float(np.degrees(np.max(np.abs(b - a)))) for a, b in zip(points[:-1], points[1:])]
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    total = float(cumulative[-1])
    g0 = float(robot.get_observation()["gripper.pos"])
    g1 = g0 if gripper is None else float(gripper)
    arm = robot_arm(robot)

    def point_at(distance):
        i = int(np.clip(np.searchsorted(cumulative, distance, side="right") - 1, 0, max(len(lengths) - 1, 0)))
        if not lengths:
            return points[-1]
        f = 0.0 if lengths[i] <= 0 else min(max((distance - cumulative[i]) / lengths[i], 0.0), 1.0)
        return points[i] + f * (points[i + 1] - points[i])

    duration, s_of_t = motion_profile(total, settings["speed"], settings["accel"], settings["profile"])
    dt = 1.0 / settings["rate"]
    t, next_tick = 0.0, time.monotonic()
    give_up = next_tick + 3 * duration + 10.0
    while t < duration and time.monotonic() < give_up:
        distance = s_of_t(t)
        q = point_at(distance)
        action = {f"{name}.pos": motor_position_deg(name, math.degrees(value), arm)
                  for name, value in zip(ARM_JOINTS, q)}
        action["gripper.pos"] = g0 + (g1 - g0) * (distance / total if total > 0 else 1.0)
        _send(robot, action)
        obs = robot.get_observation()
        if feedback_callback is not None:
            feedback_callback(obs)
        measured = np.array([math.radians(correct_joint_position_deg(n, obs[f"{n}.pos"], arm)) for n in ARM_JOINTS])
        if float(np.degrees(np.max(np.abs(measured - q)))) <= settings["max_lag"]:
            t += dt                                          # on track: the path moves on
        next_tick += dt
        time.sleep(max(0.0, next_tick - time.monotonic()))
    # the end: keep commanding the goal until the joints (and the gripper, if asked) are there. precise=False (moves
    # whose end only has to be roughly right: lifting, going home, ...) settles within LOOSE_TOL_DEG, without the
    # sag compensation's 1 deg and in at most 1 s (the precise settle could wait 3 s for the last degree)
    if not precise:
        return send_joints(robot, points[-1], gripper, steps=2, tol_deg=max(tol_deg, LOOSE_TOL_DEG),
                           gripper_tolerance=max(gripper_tolerance, 8.0), timeout=1.0,
                           feedback_callback=feedback_callback, sag=False)
    return send_joints(robot, points[-1], gripper, steps=2, tol_deg=tol_deg, gripper_tolerance=gripper_tolerance,
                       timeout=settings["settle_timeout"], feedback_callback=feedback_callback)


LOOSE_TOL_DEG = 4.0      # follow_path(precise=False): a move's end within this is close enough
