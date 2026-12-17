"""Predict the colour (red / green / blue / yellow) of every labelled object from its HSV values.

Takes the YOLO data (image + .txt) and, for each object, decides which of the four
competition colours it is. Works with both YOLO label formats:
    detection:     class cx cy w h                (bounding box)
    segmentation:  class x1 y1 x2 y2 ...           (polygon, used as an exact mask)

Pipeline per object (based on the HSV thresholding / morphology approach of the speed sign
detector, with a few additions for accuracy). Only the pixels of that object are used:
    1. Light Gaussian blur, then convert to HSV (hue in degrees 0-360, S and V in 0-1).
    2. Object mask: the label polygon (or the box), eroded so edge pixels mixing with the
       table/neighbours are dropped. With plain boxes the saturated pixels are cleaned with
       an opening and only the blob filling the box centre is kept, so a neighbour block poking into the
       box does not vote. Pixels of smaller labelled objects lying on top (blocks inside a
       bin, the gripper) are removed too.
    3. Pixel filter: drop low saturation (table, highlights) and very dark pixels (shadows).
    4. Vote: every pixel votes for each colour by its circular hue distance to the colour's
       centre (Gaussian, so red wraps across 0/360), weighted by saturation. Highest score
       wins; its share of the total vote is reported as the confidence.

Hue centres can be fitted on your own images with --calibrate (circular k-means over the
dataset, saved to config/calibration/colours.yaml and loaded automatically afterwards).

Optional: --white-balance corrects a colour cast from the room lights first, using the white
table as a grey reference (see white_balance.py). Off by default.

Usage:
    python -m perception.colour                                   # all images in images/ + labels/
    python -m perception.colour --image images/xxx.jpg            # one image (label found in labels/)
    python -m perception.colour --image a.jpg --label a.txt --show
    python -m perception.colour --save-vis colour_vis --save-txt colour_labels
    python -m perception.colour --calibrate                       # fit hue centres -> config/calibration/colours.yaml
    python -m perception.colour --white-balance                   # any of the above + white balance
"""

import argparse
import json  # noqa: F401
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import config  # noqa: E402
from core.paths import COLOURS_CALIBRATION_FILE, PERCEPTION_FILE  # noqa: E402

DATASET = ROOT / "datasets" / "yolo_dataset"      # labelled images for --calibrate (not in git)
IMG_EXT = {".jpg", ".jpeg", ".png"}
COLORS_FILE = COLOURS_CALIBRATION_FILE

# Hue centre and spread (degrees, 0-360) of each block colour: config/perception.yaml "colours". Fitted on the dataset
# with --calibrate into config/calibration/colours.yaml, which, when present, overrides these.
DEFAULT_COLORS = config.load(PERCEPTION_FILE, {}).get("colours") or {
    "red": {"hue": 353.0, "sigma": 12.0},
    "yellow": {"hue": 56.0, "sigma": 10.0},
    "green": {"hue": 181.0, "sigma": 12.0},
    "blue": {"hue": 235.0, "sigma": 12.0},
}
DRAW_BGR = {"red": (0, 0, 255), "yellow": (0, 255, 255), "green": (0, 160, 0), "blue": (255, 0, 0)}

# Default object classes to colour (classes.txt: cube cylinder dodecahedron hexagonal bin gripper).
DEFAULT_CLASSES = [0, 1, 2, 3, 4]


def load_colors(path: Path = COLORS_FILE) -> dict:
    path = Path(path)
    if path.exists():
        return config.load(path, {}) or DEFAULT_COLORS
    return DEFAULT_COLORS


def to_hsv(bgr: np.ndarray) -> np.ndarray:
    """HSV with H in degrees [0, 360) and S, V in [0, 1]."""
    blurred = cv2.GaussianBlur(bgr, (5, 5), 0)
    return cv2.cvtColor(blurred.astype(np.float32) / 255.0, cv2.COLOR_BGR2HSV)


def object_pixels(hsv, poly, box, s_min, v_min, v_max, exclude=None, stages=None):
    """Returns the H, S of the pixels that belong to the object and are reliably coloured.
    If a dict is passed as stages, the box-sized mask after each step is stored in it."""
    x1, y1, x2, y2 = box
    roi = hsv[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    k = max(3, int(0.08 * min(rh, rw)) | 1)  # erosion size scales with object size
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    if poly is not None:
        shape = np.zeros((rh, rw), np.uint8)
        cv2.fillPoly(shape, [poly - [x1, y1]], 1)
        eroded = cv2.erode(shape, kernel)
        shape = eroded if eroded.sum() >= 30 else shape
        if stages is not None:
            stages["label"] = cv2.fillPoly(np.zeros((rh, rw), np.uint8), [poly - [x1, y1]], 1)
    else:
        shape = np.ones((rh, rw), np.uint8)
        if stages is not None:
            stages["label"] = shape.copy()
    if stages is not None:
        stages["eroded"] = shape.copy()

    if exclude is not None:
        shape = shape & (1 - exclude)
    s, v = roi[..., 1], roi[..., 2]
    good = ((s > s_min) & (v > v_min) & (v < v_max)).astype(np.uint8) & shape
    if stages is not None:
        stages["no_overlap"] = shape.copy()
        stages["filter"] = good.copy()

    if poly is None:
        # Box only: clean the saturated pixels and keep the blob that best fills the box centre
        # (the object is centred in its box; a neighbour poking in sits at the edge).
        good = cv2.morphologyEx(good, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab = cv2.connectedComponents(good)
        if n > 2:
            yy, xx = np.mgrid[0:rh, 0:rw]
            centre = np.exp(-0.5 * (((xx - rw / 2) / (rw / 4)) ** 2 + ((yy - rh / 2) / (rh / 4)) ** 2))
            score = np.bincount(lab.ravel(), weights=centre.ravel(), minlength=n)[1:]
            good = (lab == 1 + np.argmax(score)).astype(np.uint8)
            good = cv2.erode(good, kernel) if cv2.erode(good, kernel).sum() >= 30 else good

    sel = good.astype(bool)
    if stages is not None:
        stages["final"] = sel
    return roi[..., 0][sel], roi[..., 1][sel]


def hue_dist(h, centre):
    d = np.abs(h - centre) % 360.0
    return np.minimum(d, 360.0 - d)


def classify(hue, sat, colors):
    """Saturation-weighted Gaussian hue vote. Returns (colour, confidence, scores)."""
    names = list(colors)
    scores = np.array([
        np.sum(sat * np.exp(-0.5 * (hue_dist(hue, colors[n]["hue"]) / colors[n]["sigma"]) ** 2))
        for n in names
    ])
    if scores.sum() <= 0:
        # Hue far from every centre: fall back to the closest centre of the circular mean hue.
        mean = circular_mean(hue, sat)
        i = int(np.argmin([hue_dist(mean, colors[n]["hue"]) for n in names]))
        return names[i], 0.0, dict(zip(names, scores.tolist()))
    i = int(np.argmax(scores))
    return names[i], float(scores[i] / scores.sum()), dict(zip(names, scores.tolist()))


def circular_mean(hue, weight=None):
    rad = np.deg2rad(hue)
    w = np.ones_like(rad) if weight is None else weight
    return float(np.rad2deg(np.arctan2(np.sum(w * np.sin(rad)), np.sum(w * np.cos(rad)))) % 360.0)
