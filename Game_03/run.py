"""THE GAME: the Final, Tower Construction Duel. One arm stacks a tower of cubes, with Game 1's camera, picker and
hardware (../Game_01_Round_01_02_03/src); the settings of its own are in config/tower.yaml.

    python run.py                       the menu: the height in blocks, Pink's sweep cycles, then Enter to build
    python run.py --arm pink --calibrate-height     read a hand-stacked tower with the camera (once per arm)
    python run.py --record-sweep        teach Pink's sweep poses by hand
    python run.py --blue-assist         Blue adds a cube to a blue base while Pink builds
    python run.py --help                every option
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import copy
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

PINK_BUILD_POINT = (0.2946546922964128, 0.2537998178111949)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "Game_01_Round_01_02_03" / "src"))   # Game 1's camera, planner and hardware
sys.path.insert(0, str(HERE / "src"))                              # stack.py, pink_sweep.py, tower_vision.py


def menu():
    while True:
        choice = input("Game 3   [B] Build tower   [Q] Quit\n> ").strip().lower()
        if choice == "q":
            return None
        if choice == "b":
            while True:
                answer = input("Height in blocks [5], or Q to quit: ").strip().lower()
                if answer == "q":
                    return None
                if not answer or answer in {str(n) for n in range(1, 11)}:
                    return int(answer or 5)
                print("Enter a number from 1 to 10.")


def sweep_count():
    while True:
        answer = input("Left-arm sweep cycles before building [0], or Q to quit: ").strip().lower()
        if answer == "q":
            return None
        try:
            count = int(answer or 0)
        except ValueError:
            count = -1
        if count >= 0:
            return count
        print("Enter a non-negative number of cycles.")


def calibrated_arm(requested, calibrations):
    if requested is not None:
        return requested
    available = [arm for arm, data in calibrations.items() if "xy" in data]
    if len(available) == 1:
        return available[0]
    if available:
        raise ValueError("Both arms have saved tower calibrations. Specify --arm blue or --arm pink.")
    raise ValueError("No saved tower calibration. Run --arm blue --calibrate-height or --arm pink --calibrate-height.")


def run(options, height):
    import cv2
    import numpy as np
    from core import arms, config
    from core.paths import arm_calibration_dir
    from games.pick_and_place import put
    from games.pick_and_place_simple import LiveCamera, game_args
    from hardware.arm import connect_robot, go_home, park_and_disconnect, read_joints_rad, send_joints
    from planning.pick_planner import HOME_Q
    from planning.kinematics import grasp_pose
    from perception.silhouette import Camera
    from planning.planner_service import ArmPlanner
    from state_machine.arm_worker import TaskActions
    from state_machine.simple_round import Board
    from planning.sweep import taped_area
    from stack import TOWER_CLEARANCE, build, home, retry_motion

    height_files = {colour: arm_calibration_dir(f"follower_{colour}") / "game3_rgb_height.yaml"
                    for colour in ("pink", "blue")}
    calibrations = {colour: config.load(path, {}, required=False) or {} for colour, path in height_files.items()}
    colour = (options.arm or "pink") if options.calibrate_height or options.blue_assist else calibrated_arm(options.arm, calibrations)
    arm = f"follower_{colour}"
    arm_label = colour.capitalize()
    other_label = "Blue" if colour == "pink" else "Pink"
    base = arms.base(arm)
    height_file = height_files[colour]
    saved = config.load(height_file.parent / "tower.yaml", {}, required=False) or {}
    saved_height = calibrations[colour]
    show = not options.headless and bool(os.name == "nt" or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    tower = None
    sweeps = 0
    sweep_poses = None
    if not options.calibrate_height:
        xy = options.tower_xy or (PINK_BUILD_POINT if options.blue_assist else saved_height.get("xy"))
        if xy is not None:
            tower = tuple(map(float, xy))
            if len(tower) != 2 or not np.isfinite(tower).all():
                raise ValueError("Tower point must contain two finite TABLE coordinates")
        elif not show:
            raise ValueError(f"No saved tower point for {arm_label}. Open the camera window and click a build point.")
        sweeps = options.sweeps
        if sweeps is None:
            sweeps = sweep_count() if colour == "pink" and not options.headless else 0
        if sweeps is None:
            return
        if sweeps:
            from pink_sweep import load_poses
            sweep_poses = load_poses()
            if options.sweep_gripper is not None:
                sweep_poses = {name: (joints, options.sweep_gripper) for name, (joints, _) in sweep_poses.items()}
                print(f"Pink sweep gripper command: {options.sweep_gripper:g}/100", flush=True)
    argv = ["--arm", arm, "--round", "colour", "--neighbour-radius", "0", "--keep-in-bin",
            "--centre", "parallax", "--bin-centre", "pixels"]
    if options.weights:
        argv += ["--weights", options.weights]
    args = game_args(argv, log_name="game3_stack")
    args.depth_mode = "NONE"
    args.cubes_only = True
    if options.tower_xy is not None and not options.calibrate_height:
        distance = np.hypot(tower[0] - base["x"], tower[1] - base["y"])
        if not args.min_reach <= distance <= args.max_reach:
            raise ValueError(f"Tower point is outside {arm_label}'s reach")
        tape = taped_area(args.sweep.get("tape"))
        if tape and not (tape[0] + .03 <= tower[0] <= tape[1] - .03 and abs(tower[1]) <= tape[2] - .03):
            raise ValueError("Tower point is too close to the taped edge")
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    count = options.workers or min(4, cpus)
    if options.calibrate_height and not show:
        raise ValueError("Height calibration needs a desktop camera window")
    if not options.calibrate_height:
        if tower is not None:
            print(f"Initial tower point TABLE {tower}", flush=True)
        print(f"{arm_label}: {height} blocks. {count} planner processes.", flush=True)
        if options.blue_assist:
            print("Blue starts first and takes turns with Pink sweep cycles. Pink then builds.", flush=True)
        elif sweeps and colour == "blue":
            print("Pink sweeps first while Blue is home, then Blue builds.", flush=True)
        else:
            print(f"{other_label} stays parked at home.", flush=True)
    camera = LiveCamera(args)
    stop = threading.Event()
    start = threading.Event()
    enter_message = "Enter to sweep, then build" if sweeps else "Enter to build"
    ready_message = f"Click a tower point | {enter_message}"
    status = {"message": ready_message if show else f"Starting {arm_label}",
              "tower": tower, "sites": {}}
    if not show:
        start.set()
    robot = other_robot = planner = blue_planner = None
    try:
        table_camera = Camera(camera.table_from_default @ camera.vision.camera_to_robot, camera.vision.cam.K)
        import tower_vision
        settings = config.load(HERE / "config" / "tower.yaml")
        colours = {name: camera.colors[name] for name in settings["block"]["colours"] if name in camera.colors}
        verify = settings["verify"]
        block_size = float(saved.get("block_size", settings["block"]["size"]))
        status["block_size"] = block_size
        def read_height(site, width, options, frame):
            sample = tower_vision.tower_height_from_image(frame, table_camera, site, width, colours, options)
            if sample and not sample["top_out_of_view"]:
                observed = sample["height"]
                base_error = np.linalg.norm(sample["base_xy"] - site)
                if np.isfinite(observed) and observed > 0 and base_error <= width:
                    return float(observed)
            return None

        # The tune applies only at the TABLE point where its samples were recorded.
        calibrated_xy = saved_height.get("xy")
        samples = saved_height.get("samples", ())
        raw_heights = np.asarray([sample["rgb_m"] for sample in samples], dtype=float)
        offsets = np.asarray([sample["layers"] * block_size - sample["rgb_m"] for sample in samples])
        use_curve = len(raw_heights) > 1 and np.isfinite(raw_heights).all() and np.all(np.diff(raw_heights) > 0)
        raw_verify = {**verify, "image_height_bias": 0.}

        def live_height(site, width, frame):
            at_saved_site = calibrated_xy is not None and np.linalg.norm(np.subtract(site, calibrated_xy)) < .005
            observed = read_height(site, width, raw_verify if at_saved_site else verify, frame)
            if observed is not None and at_saved_site:
                correction = (np.interp(observed, raw_heights, offsets) if use_curve
                              else saved_height.get("image_height_bias", verify.get("image_height_bias", 0.)))
                observed += float(correction)
                if not np.isfinite(observed) or observed <= 0.:
                    return None
            return observed

        if show:
            cv2.namedWindow("Game 3", cv2.WINDOW_NORMAL)
            tape = taped_area(args.sweep.get("tape"))

            def select_tower(event, u, v, flags, userdata):
                if event != cv2.EVENT_LBUTTONDOWN or stop.is_set() or start.is_set():
                    return
                direction = table_camera.R.T @ [(u - table_camera.K[2]) / table_camera.K[0],
                                                (v - table_camera.K[3]) / table_camera.K[1], 1.]
                if direction[2] >= -1e-6:
                    return
                # Calibration uses the first cube's top face. Normal runs click the tabletop.
                z = block_size if options.calibrate_height else 0.
                x, y, _ = table_camera.ray_to_plane(u, v, z)
                if not np.isfinite([x, y]).all():
                    return
                distance = np.hypot(x - base["x"], y - base["y"])
                if distance < args.min_reach or distance > args.max_reach:
                    status["message"] = f"Outside {arm_label}'s reach | choose another point"
                    print(f"Tower click outside {arm_label}'s reach", flush=True)
                    return
                if tape and not (tape[0] + .03 <= x <= tape[1] - .03 and abs(y) <= tape[2] - .03):
                    status["message"] = "Too close to taped edge | choose another point"
                    print("Tower click too close to the taped edge", flush=True)
                    return
                status["tower"] = (float(x), float(y))
                if options.calibrate_height:
                    start.set()
                else:
                    status["message"] = f"Tower ({x:.3f}, {y:.3f}) m | {enter_message}"
                print(f"Selected tower TABLE ({x:.3f}, {y:.3f}) m", flush=True)

            cv2.setMouseCallback("Game 3", select_tower)

        if options.calibrate_height:
            # The calibration needs an explicit click before the spot can be locked.
            status["tower"] = None

            def draw_calibration(frame, prompt):
                canvas = frame.copy()
                point = status["tower"]
                if point is not None:
                    uv = np.rint(table_camera.project([*point, block_size])[0]).astype(int)
                    cv2.drawMarker(canvas, tuple(uv), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
                    prompt += f" | TABLE ({point[0]:.3f}, {point[1]:.3f}) m"
                put(canvas, prompt, (15, 32), (0, 255, 255))
                cv2.imshow("Game 3", canvas)
                return cv2.waitKey(1) & 255

            print("Place the first cube, then click the centre of its top face. That records the spot and layer 1.")
            while not start.is_set():
                frame, _ = camera.vision.grab()
                key = draw_calibration(frame, "Place cube 1 | Click centre of its top face | Q quits")
                if key in (ord("q"), 27):
                    return
            tower = status["tower"]
            size = block_size
            uncorrected = {**verify, "image_height_bias": 0.0}
            samples = []
            print(f"RGB height calibration at TABLE {tower}, using {1000*size:.0f} mm cubes.")
            print("Park the arms away from the tower and clear the loose cubes around it.")
            for layers in range(1, 11):
                prompt = f"Add one cube for layer {layers}/10, step clear, then press Enter"
                capture = layers == 1  # The first click requests the first capture.
                while True:
                    if not capture:
                        frame, _ = camera.vision.grab()
                        key = draw_calibration(frame, prompt)
                        if key in (ord("q"), 27):
                            return
                        if key not in (10, 13):
                            continue
                    capture = False
                    readings = []
                    for _ in range(5):
                        frame, _ = camera.vision.grab()
                        readings.append(read_height(tower, size, uncorrected, frame))
                        if draw_calibration(frame, f"Reading {layers} cube(s)...") in (ord("q"), 27):
                            return
                    valid = [value for value in readings if value is not None]
                    if len(valid) >= 3:
                        observed = float(np.median(valid))
                        samples.append({"layers": layers, "rgb_m": observed})
                        print(f"{layers} cube(s) | known {1000*layers*size:.0f} mm | RGB {1000*observed:.0f} mm")
                        break
                    prompt = f"{len(valid)}/5 usable reads. Show all {layers} cubes and press Enter to retry"
                    print(prompt, flush=True)
            if any(a["rgb_m"] >= b["rgb_m"] for a, b in zip(samples, samples[1:])):
                raise RuntimeError("RGB readings did not increase with the tower. Calibration was not saved.")
            bias = float(np.median([sample["layers"] * size - sample["rgb_m"] for sample in samples]))
            for sample in samples:
                error = sample["rgb_m"] + bias - sample["layers"] * size
                print(f"{sample['layers']} cube(s) | corrected error {1000*error:+.0f} mm")
            if any(abs(sample["rgb_m"] + bias - sample["layers"] * size) > size / 2 for sample in samples):
                raise RuntimeError("Corrected error exceeds half a block. Calibration was not saved.")
            config.save(height_file, {"xy": list(tower), "image_height_bias": bias, "samples": samples})
            print(f"Saved TABLE {tower} as the automatic tower spot, with RGB offset {1000*bias:+.0f} mm.")
            return

        reach_rings = ()
        if show:
            angles = np.linspace(0., 2 * np.pi, 181)
            circle = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
            centre = np.array([base["x"], base["y"], 0.])
            reach_rings = tuple(
                np.rint(table_camera.project(centre + radius * circle)).astype(np.int32)
                for radius in (args.min_reach, args.max_reach)
            )

        to_table = {name: np.linalg.inv(arms.arm_from_table(name)) for name in (arm, "follower_blue")}
        rendered_motion = None
        traces = []
        robot = connect_robot(arm)
        if options.blue_assist:
            other_robot = connect_robot("follower_blue")
        elif sweep_poses and colour == "blue":
            other_robot = connect_robot("follower_pink")
        planner = ArmPlanner(arm, args, "process", HOME_Q, workers=count)
        worker = TaskActions(arm, robot, Board(), [], {arm: HOME_Q}, args, (send_joints, read_joints_rad), [], None)
        blue_worker = None
        blue_status = {"tower": None, "block_size": block_size, "sites": {}}
        if options.blue_assist:
            blue_args = copy(args)
            blue_args.arm = "follower_blue"
            blue_planner = ArmPlanner("follower_blue", blue_args, "process", HOME_Q, workers=count)
            blue_worker = TaskActions("follower_blue", other_robot, Board(), [], {"follower_blue": HOME_Q},
                                      blue_args, (send_joints, read_joints_rad), [], None)
        before_stack = None
        if sweep_poses:
            from pink_sweep import replay

            def before_stack(report, *, cycle_slot=nullcontext):
                left = other_robot if colour == "blue" else robot
                if colour == "blue":
                    report("Blue home; Pink preparing to sweep")
                    if not retry_motion(lambda: go_home(left), "Pink short of home", stop, report):
                        return False
                return replay(left, sweep_poses, sweeps, stop, report, settings.get("sweeps", {}),
                              home_motion={"speed": 150.0, "accel": 300.0}, cycle_slot=cycle_slot)

        def build_with_blue(control):
            def report(message):
                status["message"] = message
                print(f"[Game 3] {message}", flush=True)

            while not start.wait(.1):
                if stop.is_set():
                    return
            if stop.is_set() or not home(worker, stop, report) or not home(blue_worker, stop, report):
                return
            shared = SimpleNamespace(condition=threading.Condition(), revision=0, next_arm="follower_blue")
            pink_sweeping = before_stack is not None

            def allow_blue_base(xy):
                # Avoid building a stack in the shared reach while the taught Pink sweeps are active.
                return not pink_sweeping or np.hypot(xy[0] - base["x"], xy[1] - base["y"]) > (
                    args.max_reach + TOWER_CLEARANCE)

            @contextmanager
            def pink_sweep_slot():
                with shared.condition:
                    while (not stop.is_set() and shared.next_arm == "follower_blue"
                           and not blue_status.get("finished")):
                        shared.condition.wait(.1)
                    try:
                        yield
                    finally:
                        shared.revision += 1
                        shared.next_arm = None if blue_status.get("finished") else "follower_blue"
                        shared.condition.notify_all()

            def finish_arm(arm_status):
                with shared.condition:
                    arm_status["finished"] = True
                    shared.condition.notify_all()

            def blue_build():
                try:
                    build(blue_worker, blue_planner, camera, 2, count, stop, start, blue_status,
                          base_colour="blue", peer_status=status, shared_motion=shared, already_home=True,
                          allow_base=allow_blue_base)
                except BaseException:
                    stop.set()
                    raise
                finally:
                    finish_arm(blue_status)

            report("Blue looking for a blue base; Pink ready")
            blue_job = control.submit(blue_build)
            try:
                if before_stack is not None:
                    swept = before_stack(report, cycle_slot=pink_sweep_slot)
                    with shared.condition:
                        pink_sweeping = False
                        shared.condition.notify_all()
                    if not swept:
                        return
                build(worker, planner, camera, height, count, stop, start, status,
                      peer_status=blue_status, shared_motion=shared, already_home=True)
            except BaseException:
                stop.set()
                raise
            finally:
                finish_arm(status)
                blue_job.result()

        camera.start_loop()
        with ThreadPoolExecutor(max_workers=2 if blue_worker is not None else 1) as control:
            if blue_worker is None:
                job = control.submit(build, worker, planner, camera, height, count, stop, start, status,
                                     before_stack=before_stack)
            else:
                job = control.submit(build_with_blue, control)
            try:
                while not job.done():
                    canvas = camera.step()
                    if show:
                        inner, outer = reach_rings
                        cv2.polylines(canvas, [inner], True, (0, 145, 255), 2, cv2.LINE_AA)
                        cv2.polylines(canvas, [outer], True, (255, 205, 0), 2, cv2.LINE_AA)
                        put(canvas, f"{arm_label} reach: inner {100*args.min_reach:.0f} cm", (15, 85), (0, 145, 255))
                        put(canvas, f"Outer {100*args.max_reach:.0f} cm", (15, 110), (255, 205, 0))
                        selected = status["tower"]
                        if selected is not None:
                            uv = np.rint(table_camera.project([*selected, 0.])[0]).astype(int)
                            cv2.drawMarker(canvas, tuple(uv), (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
                        active = blue_status if blue_status.get("motion") else status
                        motion = active.get("motion")
                        blue_site = blue_status["tower"]
                        if blue_site is not None:
                            uv = np.rint(table_camera.project([*blue_site, 0.])[0]).astype(int)
                            cv2.drawMarker(canvas, tuple(uv), (255, 160, 0), cv2.MARKER_CROSS, 20, 2)
                        if motion is not rendered_motion:
                            rendered_motion = motion
                            traces = []
                            arm_to_table = to_table["follower_blue" if active is blue_status else arm]
                            for _, joints in motion or ():
                                xyz = [(arm_to_table @ [*grasp_pose(q)[0], 1.])[:3] for q in joints]
                                if len(xyz) > 1:
                                    traces.append(np.rint(table_camera.project(xyz)).astype(np.int32))
                        for line in traces:
                            cv2.polylines(canvas, [line], False, (80, 230, 80), 2)
                        if selected is not None:
                            measured = None
                            if not motion:
                                _, _, width = status["sites"].get(selected, (0, 0., block_size))
                                frame = cv2.cvtColor(camera.vision.image_mat.get_data(), cv2.COLOR_BGRA2BGR)
                                measured = live_height(selected, width, frame)
                            text = ("Tower height: unavailable" if measured is None
                                    else f"Tower height (camera): {1000*measured:.0f} mm")
                            put(canvas, text, (15, 60), (0, 255, 255))
                        put(canvas, status["message"], (15, 32), (0, 255, 0))
                        if blue_status.get("message"):
                            put(canvas, f"Blue | {blue_status['message']}", (15, 135), (255, 205, 0))
                        cv2.imshow("Game 3", canvas)
                        key = cv2.waitKey(1) & 255
                        if key in (10, 13) and not start.is_set():
                            if status["tower"] is None:
                                status["message"] = "Click a build point between the reach rings first"
                            else:
                                start.set()
                        elif key in (ord("q"), 27):
                            stop.set()
                job.result()
            finally:
                stop.set()
    finally:
        try:
            if robot is not None:
                park_and_disconnect(robot, park=False, release=False)
        finally:
            try:
                if other_robot is not None:
                    park_and_disconnect(other_robot, park=False, release=False)
            finally:
                if blue_planner is not None:
                    blue_planner.close()
                if planner is not None:
                    planner.close()
                camera.close()
                if show:
                    cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("pink", "blue"), help="arm to calibrate or run")
    parser.add_argument("--height", type=int, choices=range(1, 11))
    parser.add_argument("--tower-xy", type=float, nargs=2, metavar=("X","Y"), help="override the build point in TABLE metres for this run")
    parser.add_argument("--blue-assist", action="store_true", help="Blue adds one cube to a detected blue base while Pink builds")
    parser.add_argument("--workers", type=int, help="number of parallel PyBullet planners (default up to 4)")
    parser.add_argument("--weights", help="override Game 1's YOLO weights")
    parser.add_argument("--headless", action="store_true")
    teaching = parser.add_mutually_exclusive_group()
    teaching.add_argument("--calibrate-height", action="store_true", help="read a hand-stacked tower with the camera")
    teaching.add_argument("--record-sweep", nargs="?", const="all", choices=("all", "middle"),
                          help="teach the four sweep endpoints, or edit the optional saved middle pose")
    parser.add_argument("--sweeps", type=int, help="Pink sweep cycles before the selected arm stacks (0 skips them)")
    parser.add_argument("--sweep-gripper", type=float, metavar="0-100",
                        help="override Pink's gripper opening during sweeps (0 closed, 100 open)")
    options = parser.parse_args(argv)
    if options.blue_assist and (options.arm == "blue" or options.calibrate_height or options.record_sweep):
        parser.error("--blue-assist is for a Pink tower build")
    if options.workers is not None and options.workers < 1:
        parser.error("--workers must be positive")
    if options.sweep_gripper is not None and not 0 <= options.sweep_gripper <= 100:
        parser.error("--sweep-gripper must be between 0 and 100")
    if options.sweeps is not None and options.sweeps < 0:
        parser.error("--sweeps must be non-negative")
    if options.record_sweep and options.arm == "blue":
        parser.error("--record-sweep is for the left (Pink) arm")
    try:
        if options.record_sweep:
            from pink_sweep import record
            record(only_middle=options.record_sweep == "middle")
            return 0
        height = (options.height or 10) if options.calibrate_height else (options.height or menu())
        if height:
            run(options, height)
    except (KeyboardInterrupt, EOFError):
        return 130
    except (RuntimeError, ValueError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
