#!/usr/bin/env python3
"""Bowl and cup (Game 2, Round 1 - Pouring): collect pictures, label them, train and try the YOLO segmentation model.

One entry to the tools in this folder, run on data/yolo_pouring/ (images, labels, classes.txt (bowl, cup), roi.json);
the trained models go to training-notes/runs/. From the game folder:

    python training-notes/tools/pouring_dataset.py status        # pictures / labels / models so far
    python training-notes/tools/pouring_dataset.py capture       # ZED pictures: s = save one, a = auto, q = quit
    python training-notes/tools/pouring_dataset.py capture --interval 0.5
    python training-notes/tools/pouring_dataset.py roi select    # drag the area the bowl and cup are in (once)
    python training-notes/tools/pouring_dataset.py label         # SAM labelling (0 = bowl, 1 = cup): label the bowl,
                                                                 # n, the cup, n: saved, next picture (ENTER saves
                                                                 # with fewer)
    python training-notes/tools/pouring_dataset.py view          # check the labels
    python training-notes/tools/pouring_dataset.py train         # crop to the ROI, split, train
    python training-notes/tools/pouring_dataset.py live          # the newest model on the live camera

Anything after the step is passed on to that tool (e.g. `label --redo`, `train --epochs 150`).
After training: copy training-notes/runs/<run>/weights/best.pt to models/pouring.pt (what run.py loads).
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]            # the game folder
HERE = ROOT / "data" / "yolo_pouring"                  # the images and labels (in git)
TOOLS = Path(__file__).resolve().parent
RUNS = ROOT / "training-notes" / "runs"
STEPS = {
    "capture": "dataset_generation.py",
    "roi": "roi.py",
    "label": "dataset_segmentation.py",
    "view": "view_labels.py",
    "train": "train_seg.py",
    "live": "live_seg.py",
    "predict": "predict_seg.py",
}
IMG_EXT = {".jpg", ".jpeg", ".png"}


def status():
    images = [f for f in (HERE / "images").glob("*") if f.suffix.lower() in IMG_EXT]
    labelled = [f for f in images if (HERE / "labels" / f"{f.stem}.txt").exists()]
    counts = {}
    names = [c.strip() for c in (HERE / "classes.txt").read_text().splitlines() if c.strip()]
    for f in labelled:
        for line in (HERE / "labels" / f"{f.stem}.txt").read_text().splitlines():
            if line.split():
                c = int(line.split()[0])
                counts[names[c] if c < len(names) else c] = counts.get(names[c] if c < len(names) else c, 0) + 1
    models = sorted(RUNS.glob("*/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    print(f"pictures: {len(images)} | labelled: {len(labelled)} | objects: {counts or 'none yet'}")
    print(f"ROI: {'set' if (HERE / 'roi.json').exists() else 'not set (pouring_dataset.py roi select)'}")
    print(f"models: {len(models)}" + (f", newest {models[-1].relative_to(ROOT)}" if models else ""))


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help") or sys.argv[1] not in [*STEPS, "status"]:
        print(__doc__)
        raise SystemExit(0 if len(sys.argv) >= 2 and sys.argv[1] in ("-h", "--help") else 1)
    step, rest = sys.argv[1], sys.argv[2:]
    if step == "status":
        status()
        return
    env = dict(os.environ, YOLO_DATASET=str(HERE), YOLO_RUNS=str(RUNS))
    if step == "capture" and "--prefix" not in rest:
        rest = ["--prefix", "pour", *rest]
    if step == "label":                         # bowl, n, cup, n: saved and on to the next picture
        rest = [*(o for o in ("--next-class", "--save-when-complete") if o not in rest), *rest]
    command = [sys.executable, str(TOOLS / STEPS[step]), *rest]
    print("+", " ".join(command), f"  (dataset {HERE.relative_to(ROOT)}, models {RUNS.relative_to(ROOT)})")
    raise SystemExit(subprocess.run(command, env=env).returncode)


if __name__ == "__main__":
    main()
