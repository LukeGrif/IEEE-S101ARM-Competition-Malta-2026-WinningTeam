#!/usr/bin/env python3
"""BEFORE THE GAME, when the light or the cloths have changed: measure the four cloths' colours. No options to give.

    python colours.py

Lay the four cloths flat on the table, apart, out from under the arms, with no one leaning over the table (a shadow
changes the colour). The camera looks a few times, names each cloth after the known colour nearest its hue, prints the
old and new values, then opens a WINDOW with what it saw: the camera picture and the top view, each cloth outlined
and named (also written to outputs/cloth_folding/colours.png). Press any key in the window to close it; the new
values are then saved in config/games/cloth_folding.yaml (colours.known), when all four cloths were seen.
Then: python run.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from games.cloth_folding import main  # noqa: E402

if __name__ == "__main__":
    main(["colours", "--save", "--show"])
