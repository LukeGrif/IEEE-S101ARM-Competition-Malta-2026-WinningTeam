#!/usr/bin/env python3
"""STEP 3 - the pour poses with the BLUE arm holding the cup (and pink the bowl). Run it when the table changes:

    python pose_blue.py

Teleop starts straight away (leader_green drives follower_blue, leader_blue follower_pink, grippers too).
Put the cup in blue's gripper and the bowl in pink's, as the round grasps them:
    cup    level from the side, about 9 cm up
    bowl   by its rim from above: the MOVING jaw inside, the FIXED jaw outside, on the line from pink's base to the
           bowl's centre
Then bring both to the END of the pour: the cup over the bowl and TIPPED until the rice pours. Press Enter.
    It checks what it can (both wrists inside their limits, the cup level and tipped, the bowl held from above, the
    MOVING finger inside the bowl, the cup over the bowl) and says "ok" or "CHECK" for each, then saves.
    ONE pose: the pour's start is worked out from it (the same pose with the cup upright).
    Enter records again, q quits (the arms park).

Saved in config/rice_pour_positions.yaml as option cup_follower_blue. Next: run.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rice_pour.poses import record_poses  # noqa: E402

if __name__ == "__main__":
    record_poses("follower_blue")
