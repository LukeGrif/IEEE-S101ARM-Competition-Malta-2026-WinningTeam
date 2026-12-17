#!/usr/bin/env python3
"""THE CALIBRATION OF THE WHOLE SETUP, every step in order. No options to give.

    cd calibration
    python calibrate.py

For day 1 on a table, and afterwards for whichever step is needed: every step asks first (Enter = do it, s = skip),
so run it again any time and skip what has not changed. Close every game first (an arm's port is open in one program
only); the LeRobot environment (conda activate lerobot); for steps 3 and 4 the table empty, the lights on, the black
tape round the working area all in the camera's view (step 3);
for step 4 the marks along the tape's inside edge (it prints where).

  0. CHECK, by itself: do each arm's MOTORS hold the motor calibration that is in git (<arm>/motors.yaml, the end
     stops)? That file is THE calibration: every computer's games run the arms on it (LeRobot's own file is made
     from it by itself, nobody's old file in ~/.cache is used). But each motor also keeps its own zero point, and
     holds whatever was last written into it. When an arm was calibrated since and that is not what git has, every
     joint reads a little wrong: git's calibration is then written into the motors (it asks; nothing moves, the
     arm goes limp for it).
  1. THE MOTORS, each arm (LeRobot's own calibration, lerobot-calibrate; the default is to SKIP, and it asks for
     the arm's name typed: it replaces the calibration everyone uses): the arm limp, hold it in the MIDDLE of every
     joint's range, Enter, then every joint, the gripper too, pushed to BOTH its stops, Enter. Only when an arm is
     new, or a motor was replaced or a horn taken off.                         -> <arm>/motors.yaml (commit it)
     Then each joint's recorded span is checked against the model's stops (hard_stops.py): a span short by
     more than 6 deg means a stop was not reached: do the step again before committing.
  2. THE WRIST ROLL, each arm (after every step 1 of that arm): only the wrist goes limp; turn it by hand to both
     stops, Enter.                                                             -> <arm>/joint_offsets.yaml
  3. THE CAMERA, from the black tape: the fit is drawn on the picture; y = save, f = turned round, n = no
                                                                               -> camera.yaml
     m first, while MOUNTING the camera (camera_mount.py): live, how far the table's plane (from the depth) is
     tilted from square to the lens, and how far the large cylinder standing in the middle of the workspace is
     from the lens's axis.
  4. WHERE THE ARMS STAND, from touches (touch.py): each arm goes limp and you rest its FIXED fingertip on ~7
     marks along the tape's inside edge (measured with a ruler from an inside corner; it prints them). The table
     carries the arm, so nothing sags; the joints (the hard-stop calibration) give the tip in the arm's frame, the
     marks give it on the table: each base's x, y, turn and height; its roll and pitch too when the touches show a
     clear tilt (it asks).
     Then both, with how far apart they come out (mounted at 500 mm), and ONE question to save.  -> bases.yaml
  5. THE GRIPPERS (only after a gripper was changed; the default is to skip): a caliper, the fingertips' distance
     at a few openings, typed in MILLIMETRES.                                  -> <arm>/gripper.yaml

Everything is written in this folder, the ONE calibration every game reads; commit it afterwards. The games' own
calibrations stay with the games: Game_02_Round_01 pose_pink.py / pose_blue.py (the pour poses), Game_02_Round_02
colours.py and calibrate_grip.py, Game_03 run.py --calibrate-height and --record-sweep (the tower's place and height
reading, Pink's sweeps). After step 1 of an arm its recorded poses there (the pour poses, the sweeps) are recorded again.

The code of the steps is Game 1's (../Game_01_Round_01_02_03/src: calibration/calibrate.py the tape,
hardware/ and the model, games/pick_and_place_simple.py the gripper); the touches are touch.py, here.
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent                       # <repo>/calibration
GAME = HERE.parent / "Game_01_Round_01_02_03"                 # the steps' code
sys.path.insert(0, str(GAME / "src"))

ARMS = ("follower_pink", "follower_blue")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
KEYS = ("homing_offset", "range_min", "range_max")
# the wrist_roll's stops in the URDF [deg]: the gripper swept about the roll axis until the real meshes of the gripper
# and the wrist touch
ROLL_STOPS = (-168.06, 172.34)
ROLL_SPAN_ERROR = 6.0     # [deg] the stops read must span the model's within this, else nothing is saved
OPEN_MM = 85              # Game 1: the fingertips this far apart [mm] before every grasp and at the release


def ask(text, default="") -> str:
    try:
        return (input(text).strip().lower() or default)[:1]
    except EOFError:
        return "s"


def short(arm):
    return arm.replace("follower_", "")


# ---------------------------------------------------------------------------------------------- the motors' files
def repo_file(arm) -> Path:
    """<repo>/calibration/<arm>/motors.yaml: THE motor calibration of the arm, the one in git (the end stops)."""
    return HERE / arm / "motors.yaml"


def lerobot_file(arm) -> Path:
    """The file LeRobot reads for this arm: made from motors.yaml by core/arms.py every time it differs
    (calibration/<arm>/lerobot/<arm>.json, not in git). Nobody's own file in ~/.cache is used for a follower."""
    from core import arms as arm_config

    return arm_config.lerobot_calibration(arm)


def as_numbers(data) -> dict:
    """{joint: (homing_offset, range_min, range_max)} of a calibration (a dict of dicts, or LeRobot's objects)."""
    out = {}
    for joint in JOINTS:
        entry = (data or {}).get(joint)
        if entry is not None:
            get = entry.get if isinstance(entry, dict) else (lambda k, e=entry: getattr(e, k))
            out[joint] = tuple(int(get(k)) for k in KEYS)
    return out


def write_repo(arm, data) -> None:
    lines = [f"# LeRobot motor calibration of {arm} (each motor's id, drive mode, homing offset and range).",
             "# The calibration every computer runs this arm on: core/arms.py makes LeRobot's file from it.",
             f"# Written by calibration/calibrate.py, {time.strftime('%Y-%m-%d %H:%M')}.", ""]
    for joint in [j for j in JOINTS if j in data] + [j for j in data if j not in JOINTS]:
        lines.append(f"{joint}: {{" + ", ".join(f"{k}: {v}" for k, v in data[joint].items()) + "}")
    repo_file(arm).parent.mkdir(parents=True, exist_ok=True)
    repo_file(arm).write_text("\n".join(lines) + "\n")


def differences(a, b) -> list:
    return [j for j in JOINTS if j in a and j in b and a[j] != b[j]] + [j for j in JOINTS if (j in a) != (j in b)]


def lerobot_command(arm) -> list:
    from core import arms as arm_config

    settings = yaml.safe_load((GAME / "config" / "arms.yaml").read_text())
    kind = (settings.get("lerobot") or {}).get("follower_type", "so101_follower")
    file = lerobot_file(arm)
    return ["lerobot-calibrate", f"--robot.type={kind}", f"--robot.port={arm_config.port(arm)}",
            f"--robot.id={file.stem}", f"--robot.calibration_dir={file.parent}"]


def release(robot, limp=True) -> None:
    try:
        if hasattr(robot.config, "disable_torque_on_disconnect"):
            robot.config.disable_torque_on_disconnect = bool(limp)
        robot.disconnect()
    except Exception:                                          # noqa: BLE001
        pass


def write_to_motors(robot, arm, want) -> bool:
    """Git's calibration (the file LeRobot loaded: robot.calibration) written into the arm's motors: each motor's zero
    point and range. Nothing moves; the arm is limp while it is written (a motor's zero is not changed under
    power) and stays limp. True when the motors then hold it."""
    bus = robot.bus
    bus.disable_torque()
    bus.write_calibration(robot.calibration)
    time.sleep(0.2)
    left = differences(as_numbers(bus.read_calibration()), want)
    if left:
        print(f"    written, but the motors still differ in {', '.join(left)}")
    return not left


def check_motors(arm) -> str:
    """Step 0 for one arm: do its MOTORS hold the calibration in git (motors.yaml)? A motor keeps its own zero point
    and range; LeRobot's file comes from git by itself, but the motors only hold what was last written into them
    (the last lerobot-calibrate of that arm, on any computer). When they differ, git's is written into them (it asks).
    Returns "ok", "calibrate" (no calibration in git: step 1) or "unknown" (the arm could not be read)."""
    if not repo_file(arm).is_file():
        print(f"  {arm}: no calibration/{arm}/motors.yaml in the repo (git pull?): step 1 makes one")
        return "calibrate"
    want = as_numbers(yaml.safe_load(repo_file(arm).read_text()))
    try:
        from hardware.arm import connect_robot

        robot = connect_robot(arm)
    except BaseException as error:                             # noqa: BLE001 - not plugged in, no LeRobot here, ...
        print(f"  {arm}: could not be read ({str(error).splitlines()[0][:90]}): not checked")
        return "unknown"
    try:
        off = differences(as_numbers(robot.bus.read_calibration()), want)
    except Exception as error:                                 # noqa: BLE001
        print(f"  {arm}: its motors' calibration could not be read ({error}): not checked")
        release(robot)
        return "unknown"
    if not off:
        print(f"  {arm}: its motors hold the calibration in git (calibration/{arm}/motors.yaml)")
        release(robot)
        return "ok"
    print(f"  {arm}: its motors do NOT hold the calibration in git ({', '.join(off)} differ): the arm was calibrated "
          f"since (here or on another computer) and that was not committed, or not pulled")
    reply = ask("    Write git's calibration into the motors (nothing moves; the arm goes LIMP: rest it or hold it)? "
                "[Y/n] ", "y")
    if reply != "y":
        release(robot)
        print(f"    left as it is: {arm} reads wrong angles until this is done, or its motors are calibrated (step 1)")
        return "unknown"
    try:
        done = write_to_motors(robot, arm, want)
    except Exception as error:                                 # noqa: BLE001
        print(f"    could not be written from here ({str(error).splitlines()[0][:100]})")
        done = False
    release(robot)
    if not done and shutil.which("lerobot-calibrate"):
        # LeRobot's own way to the same: its calibration tool asks whether to use the file it was given
        print(f"\n    LeRobot's tool instead. At its question \"Press ENTER to use provided calibration file ...\" "
              f"press ENTER ONLY (not c: c would calibrate {arm} anew).\n")
        subprocess.run(lerobot_command(arm))
        lerobot_file(arm)                                      # (the file made from git again, whatever was typed)
        done = True
    print(f"    {arm}: " + ("its motors now hold the calibration in git" if done else "NOT done"))
    return "ok" if done else "unknown"


# ---------------------------------------------------------------------------------------------- 1. the motors
def motors(arm) -> bool:
    from core import arms as arm_config

    port = arm_config.port(arm)
    file = lerobot_file(arm)                                   # where LeRobot saves it; motors.yaml is made from it
    command = lerobot_command(arm)
    print(f"\nThis REPLACES {arm}'s motor calibration, the end-stop calibration committed in "
          f"calibration/{arm}/motors.yaml (and held in its motors), which every computer runs on. Only after a "
          f"motor was replaced or a servo horn taken off. Commit calibration/ afterwards so everyone gets the new one.")
    try:
        if input(f"Type {arm} to go on (anything else: not calibrated): ").strip() != arm:
            print("nothing changed")
            return False
    except EOFError:
        return False
    print("\n" + " ".join(command) + "\n")
    if not shutil.which("lerobot-calibrate"):
        print("lerobot-calibrate not found: activate the LeRobot environment first (conda activate lerobot)")
        return False
    if port.startswith("<") or (sys.platform != "win32" and not Path(port).exists()):
        print(f"{arm}: port {port} not found: is it plugged in and powered?")
        return False
    before = file.read_text() if file.is_file() else ""
    if before:
        shutil.copyfile(file, file.with_name(f"{arm}.{time.strftime('%Y%m%d_%H%M%S')}.json.bak"))
    print(f"{arm}: at LeRobot's first question type c + ENTER (ENTER alone keeps the calibration it has). Then hold "
          f"the WRIST ROLL in the middle of its turn too (cable slack); push EVERY joint to both stops.")
    if subprocess.run(command).returncode != 0 or not file.is_file():
        print(f"lerobot-calibrate did not finish for {arm}: nothing saved")
        return False
    text = file.read_text()                                    # (read before anything makes the file from git again)
    if text == before:
        print(f"{arm}: the calibration is as before (ENTER alone at LeRobot's question): nothing new saved")
        return False
    write_repo(arm, json.loads(text))
    print(f"{arm}: motors calibrated -> {repo_file(arm).relative_to(HERE.parent)} (commit it)")
    try:                                                       # did every joint reach both its stops? (hard_stops.py)
        import hard_stops

        if not hard_stops.check(hard_stops.load_stops(), arms=(arm,)):
            print(f"{arm}: do this step again, pushing the joint marked above to BOTH its stops, before committing")
    except Exception as error:                                 # noqa: BLE001 - only a check
        print(f"(the stops' check did not run: {str(error).splitlines()[0][:100]})")
    return True


# ---------------------------------------------------------------------------------------------- 2. the wrist roll
def wrist_roll(arm) -> bool:
    from hardware.arm import connect_robot
    from hardware.joint_offsets import load_fine_joint_offsets, own_offsets_file, save_fine_joint_offsets

    robot = connect_robot(arm)
    bus = robot.bus
    try:
        cal = bus.calibration["wrist_roll"]
        bus.disable_torque("wrist_roll")
        print(f"\n{arm}: the wrist_roll is free (the other joints hold the arm). Turn it to one stop, then to the "
              "other (push until the parts touch), then press Enter.\n")
        mins, maxes = bus.record_ranges_of_motion("wrist_roll")
        low, high = int(mins["wrist_roll"]), int(maxes["wrist_roll"])
        mid = (cal.range_min + cal.range_max) / 2                  # LeRobot degrees: (raw - mid) * 360 / 4095
        read_low, read_high = (low - mid) * 360 / 4095, (high - mid) * 360 / 4095
        span, model_span = read_high - read_low, ROLL_STOPS[1] - ROLL_STOPS[0]
        off_low, off_high = ROLL_STOPS[0] - read_low, ROLL_STOPS[1] - read_high
        offset = (off_low + off_high) / 2
        old = load_fine_joint_offsets(arm=arm)
        print(f"\nstops: raw {low} .. {high} -> LeRobot reading {read_low:+.1f} .. {read_high:+.1f} deg, span {span:.1f} "
              f"(model {model_span:.1f}: {span - model_span:+.1f})")
        print(f"offset {offset:+.2f} +- {abs(off_low - off_high) / 2:.2f} deg (saved now {old.get('wrist_roll', 0.0):+.2f})")
        if low <= 20 or high >= 4075:
            print("a stop is at the end of the encoder's turn (0 / 4095): the reading wrapped round. Nothing saved: "
                  "step 1 again for this arm, the wrist in the middle of its turn")
            return False
        if abs(span - model_span) > ROLL_SPAN_ERROR:
            print(f"the span is off by more than {ROLL_SPAN_ERROR} deg: a stop not reached? Nothing saved: this step again")
            return False
        if ask(f"Save wrist_roll {old.get('wrist_roll', 0.0):+.2f} -> {offset:+.2f} deg for {arm}? [y/N] ") != "y":
            print("not saved")
            return False
        file = own_offsets_file(arm)
        if file.is_file():
            shutil.copyfile(file, file.with_suffix(".yaml.bak"))
        new = dict(old)
        new["wrist_roll"] = round(offset, 4)
        save_fine_joint_offsets(new, file)
        print(f"saved {file}")
        return True
    finally:
        if hasattr(robot.config, "disable_torque_on_disconnect"):
            robot.config.disable_torque_on_disconnect = False    # the other joints keep holding the arm
        robot.disconnect()


# ---------------------------------------------------------------------------------------------- 5. the gripper
def gripper(arm) -> None:
    from games.pick_and_place_simple import check_gripper, teach_gripper

    table = HERE / arm / "gripper.yaml"
    old = table.with_name("gripper.yaml.bak")
    if table.is_file():                        # its table starts empty (the old gripper's points are not mixed in)
        shutil.move(table, old)
    check_gripper(["--arm", arm])
    if not table.is_file() and old.is_file():  # nothing measured: the old table back
        shutil.move(old, table)
        print(f"{arm}: nothing measured: the old table kept")
        return
    teach_gripper(["--arm", arm, "--mm", str(OPEN_MM)])


def own_process(command) -> None:
    """A camera step (src/calibration/calibrate.py main(command)) in a Python process of its own: its windows do not
    open in a process that has already loaded LeRobot (the two bring their own copies of the same video libraries)."""
    code = ("import sys, cv2, numpy\n"
            # OpenCV's window system started BEFORE LeRobot is loaded (the arms' step loads it): the other way round
            # its windows never appear
            "try:\n"
            "    cv2.imshow('calibration', numpy.zeros((40, 320), numpy.uint8)); cv2.waitKey(50)\n"
            "    cv2.destroyAllWindows(); cv2.waitKey(1)\n"
            "except cv2.error:\n"
            "    pass\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from calibration.calibrate import main\n"
            "main(sys.argv[2:])\n")
    try:
        if subprocess.call([sys.executable, "-c", code, str(GAME / "src"), *command], cwd=str(GAME)) != 0:
            print("that step stopped before its end")
    except KeyboardInterrupt:
        print("\nthat step was stopped (Ctrl+C); the next step:")


def step(title, question):
    print(f"\n=== {title} ===")
    return ask(question)


def main():
    print(__doc__.split("\n\n")[0])
    print("\n=== 0. CHECK: do the arms' motors hold the motor calibration in git? ===")
    state = {arm: check_motors(arm) for arm in ARMS}

    for arm in ARMS:
        need = state[arm] == "calibrate"
        reply = step(f"1. THE MOTORS: {arm}" + ("  (NEEDED: see the check above)" if need else ""),
                     "Enter = calibrate its motors now | s = skip: " if need else
                     "Enter = skip (nothing says it is needed) | c = calibrate its motors now: ")
        done = False
        if (need and reply != "s") or reply == "c":
            done = motors(arm)
        reply = step(f"2. THE WRIST ROLL: {arm}" + ("  (needed: its motors were just calibrated)" if done else ""),
                     "Enter = do it | s = skip: " if done else "Enter = skip | w = do it: ")
        if (done and reply != "s") or reply == "w":
            try:
                wrist_roll(arm)
            except BaseException as error:                         # noqa: BLE001 - the next steps still run
                print(f"{arm}: the wrist roll step stopped ({str(error).splitlines()[0][:100]})")

    reply = step("3. THE CAMERA, from the tape (the table empty, the tape all in view)",
                 "Enter = do it | m = MOUNT it first (parallel to the table, centred on the large cylinder), then the tape | "
                 "s = skip: ")
    if reply == "m":                                               # its own process: its window (OpenCV)
        try:
            subprocess.call([sys.executable, str(HERE / "camera_mount.py")], cwd=str(HERE))
        except KeyboardInterrupt:
            print("\nthe mounting view was stopped (Ctrl+C)")
    if reply != "s":
        own_process(["tape"])
    if step("4. WHERE THE ARMS STAND: each arm's fingertip on ~7 marks along the tape (the arm limp), then ONE "
            "question to save", "Enter = do it | s = skip: ") != "s":
        try:                                                       # its own process: it reads the keys in a thread
            if subprocess.call([sys.executable, str(HERE / "touch.py")], cwd=str(HERE)) != 0:
                print("the touch step stopped before its end")
        except KeyboardInterrupt:
            print("\nthe touch step was stopped (Ctrl+C); the next step:")
    for arm in ARMS:
        if step(f"5. THE GRIPPER: {arm} (only after its gripper was changed; a caliper, in MILLIMETRES)",
                "Enter = skip | g = measure it: ") == "g":
            try:
                gripper(arm)
            except BaseException as error:                         # noqa: BLE001
                print(f"{arm}: the gripper step stopped ({str(error).splitlines()[0][:100]})")
    print("\nDone. Everything is in this folder (calibration/): commit and push it, so the other computers have it.")


if __name__ == "__main__":
    main()
