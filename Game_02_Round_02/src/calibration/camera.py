"""The camera's place over the table, as the folding reads it: config/calibration/camera.yaml, written by the camera
calibration (done before this game; the tool: <repo>/calibration/calibrate.py)."""
import numpy as np

from core import config
from core.paths import CAMERA_CALIBRATION_FILE

FILE = CAMERA_CALIBRATION_FILE


def load():
    """camera.yaml as a dict ({} when there is none); a copy, safe to change."""
    return config.load_copy(FILE, {}, required=False)


def camera_to_table():
    """The 4 x 4 camera -> TABLE matrix, or None."""
    m = load().get("camera_to_table")
    return None if m is None else np.array(m, float)
