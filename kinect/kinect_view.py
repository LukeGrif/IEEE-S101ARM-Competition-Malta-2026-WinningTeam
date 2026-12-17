#!/usr/bin/env python3
"""View the saved mount with the live Kinect, or try --demo without hardware.
Use --edit for the mount and --edit-roi for the point cloud crop (the same program as calibrate_kinect.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def view(argv):
    from calibrate_kinect import main
    return main(argv[1:] if argv[:1] == ["--calibrated"] else argv)


if __name__ == "__main__":
    view(sys.argv[1:])
