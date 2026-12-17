#!/usr/bin/env python3
"""STEP 2 - the pour poses with the PINK arm holding the cup (and blue the bowl). Run it when the table changes:

    python pose_pink.py

Teleop starts straight away (leader_blue drives follower_pink, leader_green follower_blue, grippers too).
Put the cup in pink's gripper and the bowl in blue's, as the round grasps them:
    cup    level from the side, about 9 cm up
    bowl   by its rim from above: the MOVING jaw inside, the FIXED jaw outside, on the line from blue's base to the
           bowl's centre
Then bring both to the END of the pour: the cup over the bowl and TIPPED until the rice pours. Press Enter.
    It checks what it can (both wrists inside their limits, the cup level and tipped, the bowl held from above, the
    MOVING finger inside the bowl, the cup over the bowl) and says "ok" or "CHECK" for each, then saves.
    ONE pose: the pour's start is worked out from it (the same pose with the cup upright).
    Enter records again, q quits (the arms park).

Saved in config/rice_pour_positions.yaml as option cup_follower_pink. Next: pose_blue.py, then run.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rice_pour.poses import record_poses  # noqa: E402

if __name__ == "__main__":
    record_poses("follower_pink")
