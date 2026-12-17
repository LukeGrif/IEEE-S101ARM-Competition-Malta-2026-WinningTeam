#!/usr/bin/env python3
"""STEP 4 - the game: Game 2 (Two-Arm Coordination), Round 1 - Pouring, at MAX speed. No options to give.

    python run.py

What happens, in order:

  1. SET UP (once, takes a few seconds): the settings and the recorded pour poses are read; the ZED camera and the
     bowl / cup model open; both arms connect and go home; the MAX speed preset is set (config/rice_pour.yaml
     "speed: max"); the windows open; the poses above the pour are searched once.
  2. GET READY (while it waits for you; NOTHING MOVES): the camera keeps looking. Each time the cup and the bowl
     stand still somewhere new it decides which arm takes which and plans both grasps. The terminal and the camera
     window then say  READY ... Enter = START.
  3. START (you press Enter on the judges' signal): the arms move AT ONCE (the direct round: both arms at the same
     time): grasp, the bowl to its recorded hold pose, the cup to its recorded pour pose, pour, both put down, home.
     The round's time counts from the Enter.
  4. It goes back to 2 for the next run.

Keys:  Enter = start   |   q while it waits = quit (the arms park)   |   q during a round = STOP: the arms hold still
where they are, nothing is released; then r = put down what is held and go home, h = keep holding and quit.

Enter before READY still starts at once: the round then looks and plans by itself first (a little slower).

Before it: ../calibration/calibrate.py (the camera, the arms), pose_pink.py and pose_blue.py (the pour poses). Settings: config/rice_pour.yaml.
The round itself is src/rice_pour/round.py; what it writes is in outputs/.
"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from core import telemetry  # noqa: E402
from monitor.event_log import EventLog  # noqa: E402
from monitor.grasp_view import GraspView  # noqa: E402
from monitor.pybullet_view import PyBulletView  # noqa: E402
from rice_pour import pouring, views  # noqa: E402
from rice_pour.load import LoadRecorder  # noqa: E402
from rice_pour.pouring import FOLLOWERS  # noqa: E402
from rice_pour.round import (SAFETY_STOP, STOP_MESSAGE, SUCCESS, Camera, Motion, Round, hold_still,  # noqa: E402
                             log_round, speeds_in_use, time_points, wait_for_start, warm_pour_poses)


def main():
    # ---- 1. set up -------------------------------------------------------------------------------------------
    cfg = pouring.settings()
    camera = Camera(cfg["weights"], cfg["conf"])                 # the ZED + the bowl / cup model
    robots = pouring.connect_both(cfg)                           # both arms, home
    speeds = speeds_in_use(cfg)                                  # the MAX speed preset (config "speed"), set now
    event_log = EventLog()                                       # outputs/behaviour_log.jsonl
    sim = PyBulletView(list(robots), cfg["auto"]["max_reach"])   # the arms, the plans and the real paths, in 3D
    state_view = views.StateView(FOLLOWERS)                      # the round's states
    grasp_view = GraspView(FOLLOWERS)                            # how each grasp went
    meshes = views.centred_meshes({k: pouring.find_stl(k, cfg[k]) for k in ("cup", "bowl")})
    last_pump = [0.0]

    def pump():                                         # the windows, from the main thread, at most 5 times a second
        now = time.monotonic()
        if now - last_pump[0] < 0.2 or threading.current_thread() is not threading.main_thread():
            return
        last_pump[0] = now
        state_view.show()
        grasp_view.show()

    warm_pour_poses(cfg)                                # the poses near the pour, searched once now (slow), not
    motion = Motion(cfg["competition"]["move_fail_deg"], pump)      # while the arms move
    motion.install()                                    # every move published to the views and logged
    current = []                                        # the round being prepared or played

    def new_round():
        current[:] = [Round(robots, camera, cfg, motion)]
        return current[0]

    def show_objects(event):                            # the cup and the bowl in the PyBullet view
        if event["kind"] == "rice" and current:
            views.show_scene(sim, current[0], meshes)

    telemetry.subscribe(show_objects)
    hold_quit = False
    try:
        while True:
            # ---- 2. get ready: the scene watched, the arms chosen, the grasps planned; nothing moves -----------
            rnd = wait_for_start(new_round, camera, cfg, pump)
            if rnd is None:                                      # q
                break
            # ---- 3. start ------------------------------------------------------------------------------------
            pouring.STOP.clear()
            for robot in robots.values():
                robot.stopping = False
            rnd.rec = LoadRecorder(robots, cfg["auto"]["sample_period"])
            with pouring.KeyWatcher(STOP_MESSAGE):
                rnd.go()
            if rnd.pending_operator and rnd.ask_operator():
                with pouring.KeyWatcher(STOP_MESSAGE):
                    rnd.recover_after_stop()
            # ---- after the round: the logs -------------------------------------------------------------------
            motion.save()
            rnd.rec.detach()
            rnd.rec.save([rnd.result] + rnd.warnings[:2])
            log_round(rnd, speeds)
            print(f"round time {rnd.seconds} s: {time_points(rnd.seconds)} time points" if rnd.result == SUCCESS
                  else f"round not timed ({rnd.result})")
            pump()
            if rnd.hold_and_quit or rnd.result == SAFETY_STOP:
                hold_quit = True
                break
    except KeyboardInterrupt:
        print("\nstopped")
        hold_still(robots)
        hold_quit = True
    finally:
        telemetry.unsubscribe(show_objects)
        motion.uninstall()
        event_log.close()
        for view in (sim, state_view, grasp_view):
            view.close()
        if hold_quit:
            from hardware.arm import park_and_disconnect

            print("holding: the arms keep their pose (torque on); nothing is released")
            for robot in robots.values():
                park_and_disconnect(robot, park=False, release=False)
            camera.close()
        else:
            pouring.shutdown(robots, camera)


if __name__ == "__main__":
    main()
