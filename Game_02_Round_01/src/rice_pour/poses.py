"""Record the pouring positions by teleop (no camera, no model): pose_pink.py and pose_blue.py call record_poses()
with the arm that holds the cup. Saved in config/rice_pour_positions.yaml, one option per cup arm.

Teleop runs straight away (config/arms.yaml: leader_blue drives follower_pink, leader_green follower_blue, grippers
too):
  bring both arms to the END of the pour (the cup over the bowl, tipped until the rice pours), Enter: it is checked
  (below), then saved. ONE pose: the pour's start is worked out from it, the same pose with the cup upright (the cup
  arm's wrist at config rice_pour.yaml cup.upright_roll_deg: +90 pink, -90 blue), and the pour turns the wrist from
  there to the recorded angle. Enter records again, q quits.

The checks before it is saved (CHECK = not as expected; Enter does it again, s saves anyway):
  both wrists inside their limits; the cup's gripper level and the cup tipped 60-175 deg from upright; the bowl's
  gripper pointing down; the MOVING finger inside the bowl (told from which side of the grip the cup is over); the
  cup over the bowl.

The bowl: grip its rim from above as the round does: the MOVING jaw inside the bowl, the FIXED jaw outside, on the
line from the bowl arm's base to the bowl's centre. The cup: grip it level from the side, ~9 cm up.
"""
import importlib
import threading
import time

from core import arms as arm_config
from rice_pour import pouring
from rice_pour.pouring import FOLLOWERS, ROLL, deg, other_arm

KEYS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]


def connect_leader(follower):
    """The follower's leader arm (config/arms.yaml) as a LeRobot teleoperator, built as lerobot-teleoperate builds
    it (its config by type name, LeRobot's own calibration folder, id = the arm's name), in degrees; connected."""
    leader = dict(arm_config.teleop_pairs([follower])).get(follower)
    if not leader:
        raise SystemExit(f"{follower} has no leader in config/arms.yaml")
    arm_config.restore_lerobot_calibration(leader)
    for name in ("so_leader", "so101_leader", "so100_leader"):        # importing them registers their config types
        try:
            importlib.import_module(f"lerobot.teleoperators.{name}")
        except ImportError:
            pass
    base = importlib.import_module("lerobot.teleoperators")
    make = (getattr(base, "make_teleoperator_from_config", None)
            or getattr(importlib.import_module("lerobot.teleoperators.utils"), "make_teleoperator_from_config"))
    config = base.TeleoperatorConfig.get_choice_class(arm_config.lerobot_type(leader))
    device = make(config(port=arm_config.port(leader), id=leader, use_degrees=True))
    device.connect()
    print(f"{leader} drives {follower}")
    return device


class Teleop:
    """Every follower follows its leader (arm and gripper) in a background thread until stop()."""

    def __init__(self, robots, leaders):
        self.robots, self.leaders, self.lock = robots, leaders, threading.Lock()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()

    def _loop(self):
        while not self.stopped.is_set():
            with self.lock:
                for name, robot in self.robots.items():
                    action = self.leaders[name].get_action()
                    robot.send_action({k: action[k] for k in KEYS})
            time.sleep(0.02)

    def read(self):
        """Both followers' joint angles [deg] (as read_joints_rad gives them), read between two teleop steps."""
        from hardware.arm import read_joints_rad

        with self.lock:
            return {name: deg(read_joints_rad(robot)) for name, robot in self.robots.items()}

    def stop(self):
        self.stopped.set()
        if self.thread.is_alive():
            self.thread.join()


def upright_roll(cup_arm) -> float:
    """The cup arm's wrist roll [deg] with the cup UPRIGHT: where every pour starts ("tilt 0"). config rice_pour.yaml
    cup.upright_roll_deg, per arm; +90 for pink and -90 for blue without it (the level grasp: the jaws closing
    sideways, the cup standing)."""
    value = (pouring.settings().get("cup") or {}).get("upright_roll_deg")
    if isinstance(value, dict):
        value = value.get(cup_arm)
    if value is None:
        value = 90.0 if cup_arm == "follower_pink" else -90.0
    return float(value)


def wrist_limits():
    """The wrist roll's limits [deg] the planner works with: the measured stops, 1 deg inside (planning/sim.py)."""
    try:
        import yaml

        from core.paths import CALIBRATION

        low, high = yaml.safe_load((CALIBRATION / "hard_stops.yaml").read_text())["stops_deg"]["wrist_roll"]
        return float(low) + 1.0, float(high) - 1.0
    except Exception:                               # noqa: BLE001 - no such file: the URDF's
        return -157.0, 163.0


def to_table(arm, xyz):
    import numpy as np

    return (np.linalg.inv(arm_config.arm_from_table(arm)) @ np.array([*xyz, 1.0]))[:3]


def check(cup_arm, bowl_arm, cup, bowl):
    """What can be told from the two recorded poses [deg] about how the cup and the bowl are held. Returns
    [(ok, text)]; printed before anything is saved."""
    import math

    import numpy as np

    from planning.kinematics import grasp_pose

    cfg = pouring.settings()
    out = []
    low, high = wrist_limits()
    for name, arm, q in (("cup", cup_arm, cup), ("bowl", bowl_arm, bowl)):
        ok = low <= q[ROLL] <= high
        out.append((ok, f"{name} arm's wrist at {q[ROLL]:+.0f} deg, inside its limits {low:+.0f} .. {high:+.0f}" if ok else
                    f"{name} arm's wrist at {q[ROLL]:+.0f} deg is OUTSIDE {low:+.0f} .. {high:+.0f}: the round cannot "
                    f"plan to it. Turn that wrist half a turn the other way and grip again"))
    # the cup: gripped level, and tipped from upright
    cup_xyz, cup_tilt = grasp_pose([math.radians(v) for v in cup])
    out.append((abs(cup_tilt - 90.0) <= 25.0, f"the cup's gripper is level ({cup_tilt:.0f} deg from straight down; 90 = level)"
                if abs(cup_tilt - 90.0) <= 25.0 else
                f"the cup's gripper is {cup_tilt:.0f} deg from straight down, not level (90): the cup is gripped from the side"))
    turn = cup[ROLL] - upright_roll(cup_arm)
    out.append((60.0 <= abs(turn) <= 175.0, f"the cup is tipped {abs(turn):.0f} deg from upright (wrist {upright_roll(cup_arm):+.0f} "
                f"-> {cup[ROLL]:+.0f})" if 60.0 <= abs(turn) <= 175.0 else
                f"the cup's wrist is only {abs(turn):.0f} deg from upright ({upright_roll(cup_arm):+.0f} -> {cup[ROLL]:+.0f}): "
                f"is the cup tipped until the rice pours? (or cup.upright_roll_deg is wrong for this arm)"))
    # the bowl: gripped from above, the MOVING finger inside it
    bowl_xyz, bowl_tilt = grasp_pose([math.radians(v) for v in bowl])
    out.append((bowl_tilt <= 45.0, f"the bowl's gripper points down ({bowl_tilt:.0f} deg from straight down)" if bowl_tilt <= 45.0
                else f"the bowl's gripper is {bowl_tilt:.0f} deg from straight down: the bowl is gripped by its rim FROM ABOVE"))
    c = cfg.get("bowl") or {}
    radius = float(c.get("radius") or c.get("fallback_radius") or 0.05)
    inset = pouring.FIXED_FACE - float(c.get("fixed_jaw_gap", 0.0))
    angle = math.atan2(bowl_xyz[1], bowl_xyz[0]) + math.radians(bowl[ROLL])       # from the fixed finger to the moving
    towards_moving = np.array([math.cos(angle), math.sin(angle), 0.0])
    grip = to_table(bowl_arm, bowl_xyz)
    R = np.linalg.inv(arm_config.arm_from_table(bowl_arm))[:3, :3]
    d = (R @ towards_moving)[:2]
    centre_moving_in = grip[:2] + d * (radius - inset)       # the bowl's middle with the MOVING finger inside
    centre_fixed_in = grip[:2] - d * (radius + inset)        # ... with the FIXED finger inside
    cup_xy = to_table(cup_arm, cup_xyz)[:2]
    near_moving = float(np.linalg.norm(cup_xy - centre_moving_in))
    near_fixed = float(np.linalg.norm(cup_xy - centre_fixed_in))
    if abs(near_moving - near_fixed) < 0.02:
        out.append((True, "which finger is inside the bowl cannot be told from here (the cup is not clearly over one side): "
                          "LOOK: the MOVING finger inside the bowl, the FIXED finger outside"))
    elif near_moving < near_fixed:
        out.append((True, f"the MOVING finger is inside the bowl (the cup is over that side: {near_moving * 100:.0f} cm from "
                          f"the bowl's middle there, {near_fixed * 100:.0f} cm the other way)"))
    else:
        out.append((False, f"it looks as if the FIXED finger is inside the bowl (the cup is {near_fixed * 100:.0f} cm from the "
                           f"bowl's middle that way, {near_moving * 100:.0f} cm with the moving finger inside): grip the "
                           f"rim with the MOVING finger INSIDE the bowl"))
    over = min(near_moving, near_fixed)
    out.append((over <= radius + 0.12, f"the cup is over the bowl ({over * 100:.0f} cm from its middle)" if over <= radius + 0.12
                else f"the cup is {over * 100:.0f} cm from the bowl's middle: is it over the bowl?"))
    return out


def record(robots, leaders, cup_arm, bowl_arm):
    """ONE pose to give: the END of the pour (the cup tipped until the rice pours, over the bowl). The pour's start is
    worked out: the same pose with the cup upright (the cup arm's wrist at upright_roll), and the pour turns the
    wrist from there to the recorded angle."""
    teleop = Teleop(robots, leaders)
    teleop.start()
    try:
        while True:
            if input(f"\nteleop on (cup: {cup_arm}, bowl: {bowl_arm}). Bring both to the POUR position: the bowl held by "
                     "its rim from above (MOVING finger inside), the cup over it and TIPPED until the rice pours.\n"
                     "Enter = check and SAVE, q = quit ").strip().lower() == "q":
                break
            q = teleop.read()
            cup, bowl = q[cup_arm], q[bowl_arm]
            print(f"  cup  ({cup_arm}):  {cup}\n  bowl ({bowl_arm}): {bowl}\n  checks:")
            results = check(cup_arm, bowl_arm, cup, bowl)
            for ok, text in results:
                print(f"    {'ok   ' if ok else 'CHECK'}  {text}")
            if not all(ok for ok, _ in results):
                if input("  not everything is as expected (CHECK above). Enter = do it again, s = save anyway ").strip().lower() != "s":
                    continue
            upright = upright_roll(cup_arm)
            start = list(cup)
            start[ROLL] = upright                        # the pour starts with the cup upright: only the wrist turns
            option = {"cup_arm": cup_arm, "bowl_arm": bowl_arm,
                      "cup": {"grasp_roll_deg": upright, "pour_start": start, "pour_roll_deg": cup[ROLL]},
                      "bowl": {"flip": True, "hold": bowl}}
            pouring.save_option(cup_arm, option)
            print(f"  pour: the wrist turns {upright:+.1f} -> {cup[ROLL]:+.1f} deg ({cup[ROLL] - upright:+.1f}); the cup is "
                  f"grasped at {upright:+.0f} (upright)")
            if input("done. Enter = record again, q = quit ").strip().lower() == "q":
                break
    finally:
        teleop.stop()


def show():
    """What config/rice_pour_positions.yaml holds now, per cup arm."""
    options = pouring.settings().get("options") or {}
    if not options:
        print("nothing recorded yet")
    for key, o in options.items():
        print(f"{key}: cup {o['cup_arm']} (grasp roll {o['cup']['grasp_roll_deg']:.0f} deg), bowl {o['bowl_arm']}")
        print(f"  cup pour pose   {o['cup']['pour_start']}")
        if o["cup"].get("pour_roll_deg") is not None:
            print(f"  pour: wrist roll {o['cup']['pour_start'][ROLL]:.1f} -> {o['cup']['pour_roll_deg']:.1f} deg")
        print(f"  bowl hold pose  {o['bowl']['hold']}")


def record_poses(cup_arm):
    """Connect both followers and their leaders, record the option with `cup_arm` holding the cup, park the arms."""
    from hardware.arm import connect_robot

    bowl_arm = other_arm(cup_arm)
    print("recorded so far:")
    show()
    robots, leaders = {}, {}
    try:
        robots = {arm: connect_robot(arm) for arm in FOLLOWERS}
        leaders = {arm: connect_leader(arm) for arm in (cup_arm, bowl_arm)}
        record(robots, leaders, cup_arm, bowl_arm)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        for device in leaders.values():
            try:
                device.disconnect()
            except Exception:                   # noqa: BLE001 - closing anyway
                pass
        pouring.shutdown(robots, None)
    print("\nrecorded now:")
    show()
