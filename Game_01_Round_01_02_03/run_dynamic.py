#!/usr/bin/env python3
"""THE GAME: Game 1 (Pick and Place), ROUND 3 - dynamic sorting. No options to give.

    python run_dynamic.py

Both arms and the camera. the shape rules, with the bins and the objects moved during the round: the arm looks again
before every grasp and every drop.
The arms first go home (out of the camera's view); then, again and again: check the table (which objects and bins are
seen, which arm takes which object), and both arms pick and place at the same time, each with its own list.
q in the camera window or Ctrl+C stops. Before it: ../calibration/calibrate.py (the camera, the arms).
Settings: config/games/pick_and_place_simple.yaml (the game), config/games/pick_and_place.yaml (which bin).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from games.pick_and_place_simple import main  # noqa: E402

if __name__ == "__main__":
    main(["--round", "dynamic"])
