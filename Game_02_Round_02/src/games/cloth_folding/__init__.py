"""Game 2 (Two-Arm Coordination), Round 2 - Folding: each 300 mm cloth folded in half twice.

Two commands, each started by a script in the game's folder (no options to give):
    colours      colours.py   measure the four cloths' colours for config colours.known
    fast-fold    run.py       both arms at once, each folds the cloths in front of it: halves, then quarters

The parts: the perception is in perception/cloth/ (settings, tape, detect, depth, camera) and the arms' outline in
perception/arm_model.py; here (games/cloth_folding/):
    fast_fold.py   the game: one arm folds a cloth in half where it lies in one timed, non-stop move, then to a quarter
    workflow.py    the run (Run), the moves, the drags, the looks that the fast fold builds on
    fold_half.py   the fold's geometry: the arch, the IK, the corner choice
    drag.py        the drag planner (the tow model)
    touch.py       feeling the table with a fingertip (the motor's current)
    colours.py     the colour measurement
    view.py        drawing the result; live.py the perception thread; run_views.py the camera window of a run;
                   current_view.py the current plot

What each cloth comes with (perception/cloth/detect.py Cloth): an approximate colour name, its four corners in the top
view [mm] and the TABLE frame [m], its size and state (flat 300 x 300, half 300 x 150, quarter 150 x 150).
"""
from __future__ import annotations

import argparse
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    co = sub.add_parser("colours", help="measure the four cloths' colours for config colours.known (--save writes "
                                        "them)")
    co.add_argument("--save", action="store_true", help="write the measured colours into the config")
    co.add_argument("--pictures", type=int, default=5, help="pictures to measure over (the median)")
    co.add_argument("--show", action="store_true", help="show what was seen in a window (it is always saved to "
                                                         "outputs/cloth_folding/colours.png)")
    co.add_argument("--frame", default=None, help="a saved frame (.npz or picture) instead of the camera")
    co.add_argument("--resolution", choices=["HD2K", "HD1080", "HD720", "VGA"], default="HD720")
    co.add_argument("--depth-mode", default="NEURAL")
    co.add_argument("--serial", type=int, default=None)
    ff = sub.add_parser("fast-fold", help="ONE arm folds the cloth in half where it lies, in one non-stop move "
                                          "(REAL ARMS; --pull drags it towards the arm first)")
    ff.add_argument("--arm", choices=["follower_pink", "follower_blue", "both"], default=None,
                    help="the arm that folds (default: config fast_fold.arm); blue's fold is pink's mirrored; both: "
                         "each arm folds the cloths in front of it, all to a half, then to a quarter, at the same time")
    pulls = ff.add_mutually_exclusive_group()
    pulls.add_argument("--pull", action="store_true",
                       help="drag the cloth into place first (near edge just inside the tape, square, in front of "
                            "the arm), then fold; default: folded where it lies, never dragged (config "
                            "fast_fold.pull_first / pull_if_unreachable)")
    pulls.add_argument("--no-pull", action="store_true",
                       help="fold the cloth where it lies (the default now; kept for old command lines)")
    which = ff.add_mutually_exclusive_group()
    which.add_argument("--half-only", action="store_true",
                       help="the first fold only: no second fold to a quarter (config fast_fold.quarter.enabled)")
    which.add_argument("--quarter-only", action="store_true",
                       help="the cloth is already folded in half: only the second fold (the middle of its short edge "
                            "onto the far edge's middle, with a look at the top)")
    ff.add_argument("--duration", type=float, default=None,
                    help="the swing's time [s] (default: config fast_fold.duration); larger is slower")
    ff.add_argument("--loop", action="store_true",
                    help="fold again and again: after each fold lay the cloth out, Enter folds it again (the config "
                         "read again first, so cloth_folding.yaml can be tuned between folds); q + Enter stops")
    ff.add_argument("--plan-only", action="store_true",
                    help="no arm, no camera: plan the fold for a cloth lying in place and print its numbers")
    ff.add_argument("--x", type=float, default=None, help="with --plan-only: the cloth's centre, TABLE x [m]")
    ff.add_argument("--y", type=float, default=None, help="with --plan-only: the cloth's centre, TABLE y [m]")
    ff.add_argument("--yaw", type=float, default=None, help="with --plan-only: the cloth's turn [deg]")
    ff.add_argument("--resolution", choices=["HD2K", "HD1080", "HD720", "VGA"], default="HD720")
    ff.add_argument("--depth-mode", default="NEURAL")
    ff.add_argument("--serial", type=int, default=None)
    args = ap.parse_args(argv)

    from perception.cloth import settings

    s = settings.load()
    if args.command == "colours":
        from games.cloth_folding.colours import main as colours

        return colours(args, s)
    from games.cloth_folding.fast_fold import main as fast_fold

    return fast_fold(args, s)


def analyse(image, cloud, s, view=None, exclude=None, find=True):
    """The cloths in a picture (and its depth cloud, or None): perception.detect with the ZED's heights. view: the
    last good top view; find=False uses it without looking for the tape again; exclude: the arms' mask."""
    from perception.cloth.depth import HeightMap
    from perception.cloth.detect import Result, detect
    from perception.cloth.tape import TopView, find_tape

    found = True
    if find or view is None:                     # the tape looked for once here; detect() is given the view
        corners = find_tape(image)
        if corners is not None:
            view = TopView(corners, s, image.shape)
        elif view is None:
            return Result(view=None, cloths=[], table_ab=(0, 0), threshold=0.0, tape_found=False, exclude=exclude)
        else:
            found = False                        # not seen now: the last good view
    depth = None
    if cloud is not None:
        try:
            depth = HeightMap.from_cloud(cloud, view)
        except ValueError as error:
            print(f"(no depth: {error})")
    result = detect(image, s, view=view, depth=depth, exclude=exclude, find=False)
    result.tape_found = found
    return result
