#!/usr/bin/env python3
"""THE GAME: Game 1 (Pick and Place), ROUND 2 - shape sorting. No options to give.

    python run_shape.py

Both arms and the camera. each object goes into the bin its SHAPE belongs to (config/games/pick_and_place.yaml: shape).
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
    main(["--round", "shape"])
