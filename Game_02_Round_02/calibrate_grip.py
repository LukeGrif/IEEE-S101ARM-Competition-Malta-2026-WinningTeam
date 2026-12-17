#!/usr/bin/env python3
"""TUNING THE GRIP (after a gripper was changed): ONE cloth, ONE arm, folded again and again. No options to give.

    python calibrate_grip.py

Lay ONE cloth flat in front of the arm (pink by default), the other arm at home. It asks which arm and which folds,
then folds; after each fold the arm is home again. Lay the cloth out again and press Enter: it folds again, with
config/games/cloth_folding.yaml READ AGAIN first. q + Enter (or q in the camera window) stops.

THE TUNING WINDOW opens with it, in the browser (a page from this computer only, http://127.0.0.1:8765; the address
is printed too): the few values that matter most as number boxes: the SPEEDS, the first fold's MIDDLE and END
points, the second fold's top and END point. (Every other value below is changed in the file itself.) Change a
value, then
    Save                the changed values written into config/games/cloth_folding.yaml (only those lines)
    Save + fold again   the same, and the next fold starts (lay the cloth out again first)
    Undo all            every value back to what it was when the window opened
    Stop the folds      ends the loop after the fold running
Orange = changed, not saved yet. Each value has limits (shown beside it). The file as it was before the first save
is kept as config/games/cloth_folding.yaml.before_tuning. Editing the file by hand between folds works as before.

What to watch in the terminal after each fold:
    "no contact felt down to the line's end"    the finger never felt the table: it stopped at the end of its way down
                                                (press_depth past where the table is expected), maybe above the cloth
    "the gripper closed on nothing"             the jaws shut without the cloth between them
    "fast fold: flat 30x x 30x mm (NOT half)"   the fold was not made: the corner slipped out, or was never held
    outputs/cloth_folding/<time>/touch.csv      the way down, step by step: asked height, real height, motor currents

THE VALUES TO TUNE, all in config/games/cloth_folding.yaml (one at a time, small steps):

  the FIRST fold (flat -> half): section "fold:" (and "fast_fold:" where it says so)
    open_cmd      60     how far the jaws are open (0-100) going down onto the corner: the moving jaw must come down
                         OUTSIDE the cloth. New, longer or wider fingers: try 50-70
    press_depth   0.006  how far [m] the fingers go on down past the table's expected height. Not gripping, "no
                         contact felt": more (0.008, 0.010). The arm pushing hard into the table: less
    press_dwell   0.15   held pressed this long [s] before the jaws close
    close_speed   50     how fast the jaws close [0-100 per s]: slower (30) pushes the cloth away less
    grip_dwell    0.15   held closed this long [s] before the swing
    inset (fast_fold:)  0.028   the fixed finger this far [m] inside the corner. The corner slipping out: more (0.035);
                         the finger landing beside the cloth: more too; a bulky fold: less
    contact_ma (fold_half:)  60  the motor current rise [mA] that counts as "the table felt": lower (40) if it never
                         feels it and presses too deep

  the SECOND fold (half -> quarter): section "fast_fold: quarter:"
    open_cmd      75     as above, for the half's edge (two layers)
    inset         0.04   the fixed finger this far inside the half's edge
    contact_ma    25     as above
    press_dwell   0.3

  the fingers themselves: <repo>/calibration/<arm>/gripper.yaml (the caliper table) says how wide the jaws are at
  each opening: <repo>/calibration/calibrate.py (its step 5) measures it (in millimetres).
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from games.cloth_folding import main  # noqa: E402
from games.cloth_folding import tune_gui  # noqa: E402

if __name__ == "__main__":
    reply = input("Which arm? Enter = pink | b = blue: ").strip().lower()
    arm = "follower_blue" if reply[:1] == "b" else "follower_pink"
    reply = input("Which folds? Enter = the first fold only (flat -> half) | 2 = both folds | q = only the second "
                  "(lay a cloth folded in half): ").strip().lower()
    folds = {"2": [], "q": ["--quarter-only"]}.get(reply[:1], ["--half-only"])
    print(f"\n{arm}: lay ONE cloth flat in front of it. After each fold: change values in the TUNING WINDOW (it opens "
          f"in the browser), lay the cloth out again, then its 'Save + fold again' button (or Enter here) folds "
          f"again; 'Stop the folds' (or q + Enter) stops.\n")
    tune_gui.clear_flags()
    window = subprocess.Popen([sys.executable, str(HERE / "src" / "games" / "cloth_folding" / "tune_gui.py")])
    try:
        main(["fast-fold", "--arm", arm, "--loop", *folds])
    finally:
        window.terminate()
        tune_gui.clear_flags()
