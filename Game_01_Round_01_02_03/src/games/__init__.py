"""The competition games: one script per game, built from the shared parts (perception/, planning/,
state_machine/, hardware/) and its rules in config/games/<game>.yaml. Run one with `python run_game.py <game>`.

Robot Arm AI Challenge (docs/Robot-Championship-2026-V0.5.pdf, section 5.8):
    pick_and_place          Game 1: colour sort, shape sort, dynamic sort
    pick_and_place_simple   Game 1 with the simple behaviour tree, built step by step (step 1: check the table)
    two_arm_coordination    Game 2: pouring, folding, wrap and pack     (not implemented yet)
    cloth_folding           Game 2 round 2, cloth folding: step 1, the perception (games/cloth_folding/)
    final                   Final, Tower Construction Duel: tower building only (games/final/)
    rice_pour               Game 2, round 1: rice pouring (games/rice_pour/; poses from its calibrate.py)
    rice_pour_auto          the same as a state machine with checks, re-detection and load graphs
    rice_pour_comp          the cleaned-up competition runner: checked motion, safe stop, Game 1 views, scoring
    showcase                every live view at once (YOLO, HSV, depth, top view, cup / bowl, cloth, PyBullet twin)
                            for filming the features; nothing moves by itself
    throw                   the final's throw: pick a cube and throw it straight ahead (games/throw/; no aiming yet)
"""

GAMES = {
    "pick_and_place": "games.pick_and_place",
    "pick_and_place_simple": "games.pick_and_place_simple",
    "two_arm_coordination": "games.two_arm_coordination",
    "cloth_folding": "games.cloth_folding",
    "final": "games.final",
    "rice_pour": "games.rice_pour.run",
    "rice_pour_auto": "games.rice_pour.autonomous",
    "rice_pour_comp": "games.rice_pour.competition",
    "throw": "games.throw",
    "showcase": "games.showcase",
}
