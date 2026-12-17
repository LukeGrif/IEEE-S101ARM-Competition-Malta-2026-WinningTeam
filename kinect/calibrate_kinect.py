#!/usr/bin/env python3
"""Open the Kinect, segmentation and model views with the saved mount and point cloud crop."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from calibration.kinect_mount import MOUNT_FILE, Mount, measurements


def mount_summary(mount):
    return (f"lens {mount.distance_cm:g} cm from our midpoint at {mount.mount_bearing_deg:+g} deg, "
            f"{mount.height_cm:g} cm high; yaw {mount.yaw_deg:+g}, pitch down {mount.pitch_down_deg:+g} deg; "
            f"origins {mount.origins_cm:g} cm apart, opposing bases {mount.opponent_gap_cm:g} cm apart")


def layout(mount):
    from monitor.kinect_layout import Scene, p

    scene = Scene(mount)
    try:
        while p.isConnected(scene.client):
            keys = p.getKeyboardEvents(physicsClientId=scene.client)
            for key in "erq":
                if keys.get(ord(key), 0) & p.KEY_WAS_TRIGGERED:
                    return key
            time.sleep(.025)
    finally:
        scene.close()
    return "q"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true", help="use the real Kinect (default)")
    group.add_argument("--demo", action="store_true", help="test the same views with a rendered six-block tower")
    group.add_argument("--layout", action="store_true", help="open only the orbitable PyBullet scene, without USB")
    edits = parser.add_mutually_exclusive_group()
    edits.add_argument("--edit", dest="edit", action="store_const", const="e", help="edit and save the mount measurements")
    edits.add_argument("--edit-roi", dest="edit", action="store_const", const="r", help="edit and save the opposing workspace crop")
    args = parser.parse_args(argv)
    existing = MOUNT_FILE.is_file()
    mount = Mount.read(MOUNT_FILE) if existing else Mount(distance_cm=27.5, height_cm=10)
    edit = args.edit
    while True:
        if edit:
            print("Stand behind Pink looking across. Press Enter to keep each displayed value.")
            if edit == "r":
                print("Point cloud crop around the opposing team's midpoint, in table coordinates.")
            mount = measurements(mount, roi=edit == "r")
        if edit or not existing:
            # Persist before a GUI or USB device is opened, including on the first run.
            mount.save(MOUNT_FILE)
            existing = True
        print(f"{MOUNT_FILE}\nUsing {mount_summary(mount)}", flush=True)
        for name, base in zip(("Left", "Right"), mount.bases):
            uv = mount.project(base)
            inside = uv is not None and 0 <= uv[0] < 640 and 0 <= uv[1] < 480
            where = f"pixel ({uv[0]:.0f}, {uv[1]:.0f})" if inside else "outside the predicted Kinect image"
            print(f"{name} opposing base: {where}")
        lo, hi = mount.roi_bounds() * 100
        print(f"Initial crop from our midpoint (cm): forward {lo[0]:g} to {hi[0]:g}, "
              f"left {lo[1]:g} to {hi[1]:g}, above table {lo[2]:g} to {hi[2]:g}.")
        print("E edits the mount, R edits the point cloud crop, Q closes the view.", flush=True)
        if args.layout:
            action = layout(mount)
        else:
            from perception.kinect_observer import live
            action = live(mount, demo=args.demo)
        if action not in ("e", "r"):
            return
        edit = action


if __name__ == "__main__":
    main()
