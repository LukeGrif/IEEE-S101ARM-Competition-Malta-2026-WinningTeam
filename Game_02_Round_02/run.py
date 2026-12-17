#!/usr/bin/env python3
"""THE GAME: Game 2 (Two-Arm Coordination), Round 2 - Folding. No options to give.

    python run.py

Both arms at once, each folding the cloths in front of it: every cloth to a half, then to a quarter (the fast fold,
src/games/cloth_folding/fast_fold.py). The camera calibration and the arms' calibration are in config/; run
colours.py first when the light or the cloths have changed. Settings: config/games/cloth_folding.yaml (fast_fold).
What a run writes is in outputs/cloth_folding/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from games.cloth_folding import main  # noqa: E402

if __name__ == "__main__":
    main(["fast-fold", "--arm", "both"])
