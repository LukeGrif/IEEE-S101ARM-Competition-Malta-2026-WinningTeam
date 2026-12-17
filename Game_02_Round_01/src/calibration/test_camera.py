"""Offline test of the camera calibration (calibration/camera.py, what calibrate.py runs): a made-up picture and point
cloud of the table with its black tape, seen from a known camera pose; the fit must find that pose again. No camera.

    python src/calibration/test_camera.py             # from the game folder
    python -m pytest src/calibration/test_camera.py
"""
import builtins
import contextlib
import io
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cv2  # noqa: E402

import calibration.camera as cal  # noqa: E402
from core import config  # noqa: E402

INTRINSICS = (530.0, 530.0, 640.0, 360.0)             # fx, fy, cx, cy of a 1280 x 720 picture
SIZE = (720, 1280)


def turned(T, shift, yaw_deg):
    """T (camera -> TABLE) with the TABLE frame shifted by `shift` [m] and turned yaw_deg about z: a wrong calibration."""
    a = math.radians(yaw_deg)
    M = np.eye(4)
    M[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    M[:3, 3] = shift
    return M @ T


def scene(T, model):
    """(BGR picture, point cloud in the camera frame) of an empty light table with the tape, for a camera at T."""
    fx, fy, cx, cy = INTRINSICS
    v, u = np.mgrid[0:SIZE[0], 0:SIZE[1]]
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones(SIZE)], axis=-1)        # camera frame, z = 1
    R, t = T[:3, :3], T[:3, 3]
    s = -t[2] / (rays @ R[2])                                                      # where each ray meets z = 0
    cloud = (rays * s[..., None]).astype(np.float32)
    table = cloud.reshape(-1, 3) @ R.T + t
    corners, half = model
    _, dist = cal._closest_on_rectangle(table[:, :2], corners)
    frame = np.full((*SIZE, 3), 200, np.uint8)
    frame[(dist <= half).reshape(SIZE)] = 30
    return frame, cloud


class Run:
    """calibrate_from_tape() on a made-up scene: the camera, the windows and the keyboard replaced; camera.yaml and
    the picture in a temporary folder."""

    def __init__(self, truth, saved, answers):
        self.truth, self.saved, self.answers = truth, saved, list(answers)

    def __enter__(self):
        tmp = Path(tempfile.mkdtemp(prefix="calibrate_test_"))
        s = cal.settings()
        area = s["area"]
        frame, cloud = scene(self.truth, cal.tape_model(area["size"], area["near"], area["tape"], area["side"]))
        self.old = (cal.FILE, cal.OUTPUTS, cal.open_zed, cal.grab, cv2.imshow, cv2.waitKey, cv2.destroyAllWindows,
                    builtins.input)
        cal.FILE, cal.OUTPUTS = tmp / "camera.yaml", tmp
        if self.saved is not None:
            cal.save({"camera_to_table": self.saved.tolist()})
        cal.open_zed = lambda serial=None: type("Zed", (), {"close": lambda self: None})()
        cal.grab = lambda zed, frames=10: (frame, cloud)
        cv2.imshow = cv2.destroyAllWindows = lambda *a, **k: None
        cv2.waitKey = lambda *a, **k: -1
        builtins.input = lambda prompt="": self.answers.pop(0)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            cal.calibrate_from_tape()
        self.output, self.file, self.picture = out.getvalue(), cal.FILE, tmp / "calibrate" / "tape.jpg"
        self.result = cal.camera_to_table()
        return self

    def __exit__(self, *exc):
        (cal.FILE, cal.OUTPUTS, cal.open_zed, cal.grab, cv2.imshow, cv2.waitKey, cv2.destroyAllWindows,
         builtins.input) = self.old
        return False


def real_calibration():
    """The pose in config/calibration/camera.yaml: a realistic camera over the table."""
    return np.array(config.load(cal.FILE)["camera_to_table"], float)


def off(T, truth):
    """(mm between the camera positions, degrees between the orientations)."""
    turn = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ truth[:3, :3]) - 1) / 2, -1, 1)))
    return 1000 * float(np.linalg.norm(T[:3, 3] - truth[:3, 3])), float(turn)


def test_finds_the_camera_again_from_a_wrong_calibration():
    truth = real_calibration()
    with Run(truth, turned(truth, [0.02, -0.015, 0.0], 3.0), ["y"]) as run:
        mm, deg = off(run.result, truth)
    assert "looks good" in run.output, run.output[-600:]
    assert mm < 2.0 and deg < 0.2, f"camera {mm:.1f} mm, {deg:.2f} deg from the truth"
    assert run.picture.is_file()
    saved = config.load(run.file)
    assert saved["camera"]["method"].startswith("tape") and saved["tape"]["size"] == [0.8, 0.5], saved


def test_n_does_not_save():
    truth = real_calibration()
    wrong = turned(truth, [0.02, -0.015, 0.0], 3.0)
    with Run(truth, wrong, ["n"]) as run:
        kept = run.result
    assert np.allclose(kept, wrong), "n must leave camera.yaml as it was"
    assert "Not saved" in run.output


def test_f_turns_the_fit_round():
    truth = real_calibration()
    with Run(truth, truth, ["f", "y"]) as run:               # f: the other way round, saved
        flipped = run.result
    mm, deg = off(flipped, truth)
    assert deg > 170, f"f must turn the fit 180 deg (it is {deg:.0f} deg from the first)"
    with Run(truth, truth, ["f", "f", "y"]) as run:          # f twice: back again
        mm, deg = off(run.result, truth)
    assert mm < 2.0 and deg < 0.2, f"camera {mm:.1f} mm, {deg:.2f} deg from the truth"


def test_first_calibration_without_a_saved_one():
    truth = real_calibration()
    with Run(truth, None, ["y"]) as run:                     # nothing saved: either way round is a fit; f picks
        mm, deg = off(run.result, truth)
    assert (mm < 2.0 and deg < 0.2) or deg > 170, f"camera {mm:.1f} mm, {deg:.2f} deg from the truth"


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}", flush=True)
            except Exception as exc:                        # noqa: BLE001 - report and go on
                failed += 1
                print(f"FAIL  {name}: {type(exc).__name__}: {exc}", flush=True)
    raise SystemExit(1 if failed else 0)
