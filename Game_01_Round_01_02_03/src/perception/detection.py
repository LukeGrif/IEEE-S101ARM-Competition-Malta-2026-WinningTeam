"""YOLO + ZED helpers shared by every script: ROI, camera calibration, weights, point-cloud
object centres and the top-face silhouette fit.

Coordinates are in the default arm's base frame given by config/calibration/camera_transform.npy (from the camera
calibration, config/calibration/camera.yaml).
"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import config  # noqa: E402
from core.paths import ROOT as REPO_ROOT  # noqa: E402  (the game folder; ROOT above is src/)
from core.paths import CAMERA_TRANSFORM_FILE, OBJECTS_DIR, PERCEPTION_FILE, YOLO_DIR, YOLO_RUNS  # noqa: E402

ROI_FILE = PERCEPTION_FILE                     # the ROI is the "roi" section of config/perception.yaml
CALIBRATION_FILE = CAMERA_TRANSFORM_FILE
RUNS = YOLO_RUNS
OBJECT_STL_FILES = {
    "cube": OBJECTS_DIR / "cube_large.stl",
    "cylinder": OBJECTS_DIR / "cylinder_large.stl",
    "dodecahedron": OBJECTS_DIR / "dodecahedron_large.stl",
    "hexagonal": OBJECTS_DIR / "hexagonal_prism_large.stl",
    "hexagonal_prism": OBJECTS_DIR / "hexagonal_prism_large.stl",
}
# Every size of each object (YOLO does not tell them apart): {class: {"small": stl, "large": stl}}
OBJECT_SIZES = {name: {size: path.with_name(path.name.replace("_large", f"_{size}")) for size in ("small", "large")
                       if path.with_name(path.name.replace("_large", f"_{size}")).is_file()}
                for name, path in OBJECT_STL_FILES.items()}
IGNORED_OBJECT_CLASSES = {"gripper", "bin"}
# The bins (Game 1): "Stackable box v2", 100 x 132 x 80 mm, its long side along its own y, its low scooped front at -y
# (mm, centred on its footprint, standing on z = 0). The camera fits this footprint to each bin's outline for its
# centre and its angle (perception/live.py bin_pose_from_outline); the planner, the coordinator's drop point, the live
# PyBullet view and the simulator use its size (bin_size). --box-size / --box-height override it (a square bin).
BIN_STL_FILE = OBJECTS_DIR / "bin.stl"
OLD_BIN = {"short": 0.15, "long": 0.15, "height": 0.08, "floor": 0.004}     # the square bin used before the STL
_BIN = {}


def bin_geometry() -> dict:
    """The bin from BIN_STL_FILE [m]: short, long (its footprint's sides: x and y in its own frame), height, floor
    (the top of its floor inside, where a dropped object lands), stl (the path, or None). Without the file: the old
    square bin (OLD_BIN). Worked out once."""
    if not _BIN:
        if BIN_STL_FILE.is_file():
            from hardware.gripper import _stl_vertices

            v = _stl_vertices(BIN_STL_FILE)
            scale = 1000.0 if np.ptp(v[:, 2]) > 1.0 else 1.0           # mm or m
            v = v / scale
            tris = v.reshape(-1, 3, 3)
            _BIN.update(short=float(np.ptp(v[:, 0])), long=float(np.ptp(v[:, 1])), height=float(np.ptp(v[:, 2])),
                        floor=_floor_top(tris, v[:, :2].mean(axis=0)), stl=BIN_STL_FILE)
        else:
            _BIN.update(OLD_BIN, stl=None)
    return dict(_BIN)


def _floor_top(tris, xy):
    """The top of the solid at xy, counted from the table: where the first solid interval of the vertical line ends."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    d0, d1 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2]
    den = d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0]
    ok = np.abs(den) > 1e-15
    px, py = xy[0] - a[:, 0], xy[1] - a[:, 1]
    safe = np.where(ok, den, 1.0)
    u, w = (px * d1[:, 1] - py * d1[:, 0]) / safe, (d0[:, 0] * py - d0[:, 1] * px) / safe
    hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1)
    z = np.unique(np.round(a[hit, 2] + u[hit] * (b[hit, 2] - a[hit, 2]) + w[hit] * (c[hit, 2] - a[hit, 2]), 6))
    return float(z[1]) if len(z) >= 2 else 0.0


def bin_size(box_size=None, box_height=None):
    """(half_x, half_y, height) of a bin in its own frame [m]: the STL's (bin_geometry), or with --box-size a square
    of that side (the old model) and with --box-height that height."""
    g = bin_geometry()
    half_x, half_y = (box_size / 2, box_size / 2) if box_size else (g["short"] / 2, g["long"] / 2)
    return half_x, half_y, float(box_height) if box_height else g["height"]


def _turn(yaw_deg):
    a = np.radians(yaw_deg or 0.0)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def bin_corners(xy, yaw_deg, half_x, half_y):
    """The four corners (4 x 2) of a bin at xy turned by yaw_deg (its own x / y axes turned that much; None = 0)."""
    local = np.array([[half_x, half_y], [half_x, -half_y], [-half_x, -half_y], [-half_x, half_y]])
    return np.asarray(xy[:2], float) + local @ _turn(yaw_deg).T


def bin_reach_along(direction, yaw_deg, half_x, half_y):
    """From a bin's centre to its outside wall along `direction` (x, y; any length) [m]."""
    d = _turn(yaw_deg).T @ np.asarray(direction[:2], float)
    d = d / max(np.linalg.norm(d), 1e-12)
    return float(min(half_x / abs(d[0]) if abs(d[0]) > 1e-9 else np.inf,
                     half_y / abs(d[1]) if abs(d[1]) > 1e-9 else np.inf))


def settings() -> dict:
    """config/perception.yaml as a dict."""
    return config.load(PERCEPTION_FILE, {})


def load_roi(required: bool = True) -> dict | None:
    """The image region YOLO looks at: {x, y, w, h, ref_size} (config/perception.yaml "roi")."""
    roi = settings().get("roi")
    if not roi and required:
        raise SystemExit(f"No 'roi' in {PERCEPTION_FILE}; set it with "
                         "`python dev/dataset_tools/yolo_dataset/roi.py select` (or edit it here)")
    return dict(roi) if roi else None


def latest_weights() -> Path:
    """The YOLO weights to use: config/perception.yaml yolo.weights (a path relative to the repo root), or with
    "latest" the newest runs/segment/*/weights/best.pt, else the newest models/yolo/*.pt."""
    chosen = str(settings().get("yolo", {}).get("weights", "latest"))
    if chosen != "latest":
        path = Path(chosen).expanduser()
        path = path if path.is_absolute() else REPO_ROOT / path
        if not path.is_file():
            raise SystemExit(f"YOLO weights {path} not found (config/perception.yaml yolo.weights)")
        return path
    candidates = sorted(RUNS.glob("*/weights/best.pt"), key=lambda path: path.stat().st_mtime)
    candidates = candidates or sorted(YOLO_DIR.glob("*.pt"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise SystemExit(f"No YOLO weights: none under {RUNS} or {YOLO_DIR}; copy best.pt into models/yolo/, "
                         "set config/perception.yaml yolo.weights, or pass --weights")
    return candidates[-1]


def roi_for_frame(frame_shape, roi_data):
    height, width = frame_shape[:2]
    ref_width, ref_height = roi_data.get("ref_size", [width, height])
    sx, sy = width / ref_width, height / ref_height
    x = round(roi_data["x"] * sx)
    y = round(roi_data["y"] * sy)
    w = round(roi_data["w"] * sx)
    h = round(roi_data["h"] * sy)
    if x < 0 or y < 0 or x + w > width or y + h > height or w <= 0 or h <= 0:
        raise ValueError(f"ROI {(x, y, w, h)} does not fit camera frame {(width, height)}")
    return x, y, w, h


def load_camera_transform(path):
    """camera -> the default arm's base frame (4 x 4). For the repo's camera_transform.npy it is rebuilt from
    config/calibration/camera.yaml's camera_to_table and the CURRENT config/arms.yaml, so a base edited by hand in config/arms.yaml cannot leave
    the vision in a stale frame (pick and place converts back to the TABLE frame with the current config/arms.yaml); the
    .npy is rewritten when it was stale. Any other path (a saved case) is read as it is."""
    if Path(path).resolve() == CALIBRATION_FILE.resolve():
        try:
            from calibration.calibrate import arm_from_table, camera_to_table, default_arm

            to_table = camera_to_table()
        except Exception as error:                     # noqa: BLE001 - fall back to the .npy
            print(f"Note: could not read config/calibration/camera.yaml ({error}); using {path.name}")
            to_table = None
        if to_table is not None:
            fresh = arm_from_table(default_arm()) @ to_table
            if path.exists():
                old = np.load(path)
                if old.shape == (4, 4) and not np.allclose(old, fresh, atol=1e-6):
                    print(f"Note: {path.name} was made with an older config/arms.yaml base; rebuilt from config/calibration/camera.yaml "
                          f"({1000 * np.linalg.norm(old[:3, 3] - fresh[:3, 3]):.0f} mm apart) and saved")
                    np.save(path, fresh)
            else:
                np.save(path, fresh)
            return fresh
    if not path.exists():
        raise SystemExit(
            f"Camera calibration not found: {path}\n"
            "Calibrate the camera first: python 02_calibrate.py camera tape (or camera aruco)"
        )
    transform = np.load(path)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise SystemExit(f"Invalid camera calibration matrix in {path}; expected a finite 4x4 matrix")
    if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-5):
        raise SystemExit(f"Invalid homogeneous-transform last row in {path}: {transform[3]}")
    return transform


def transform_point(transform, point):
    return (transform @ np.append(np.asarray(point, dtype=float), 1.0))[:3]


def camera_intrinsics(zed, cloud_xyz=None):
    """fx, fy, cx, cy of the left ZED camera; falls back to fitting a pinhole model to the cloud."""
    try:
        info = zed.get_camera_information()
        left = getattr(info, "camera_configuration", info).calibration_parameters.left_cam
        return left.fx, left.fy, left.cx, left.cy
    except Exception as error:
        if cloud_xyz is None:
            raise
        print(f"Could not read ZED intrinsics ({error}); estimating them from the point cloud")
        from perception.silhouette_live import intrinsics_from_cloud

        return intrinsics_from_cloud(np.asarray(cloud_xyz)[..., :3])


def visible_surface_center(
    cloud,
    polygon,
    roi,
    min_depth,
    max_depth,
    min_points,
    camera_to_table,
    z_tolerance_m=0.015,
):
    """Return a robust full-mask point-cloud center in calibrated table coordinates."""
    x0, y0, width, height = roi
    poly = np.asarray(polygon, dtype=np.float32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(poly).astype(np.int32)], 1)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None, 0, None, None

    camera_xyz = cloud[y0 : y0 + height, x0 : x0 + width, :3][ys, xs]
    valid = np.isfinite(camera_xyz).all(axis=1) & (camera_xyz[:, 2] >= min_depth) & (camera_xyz[:, 2] <= max_depth)
    camera_xyz = camera_xyz[valid]
    xs, ys = xs[valid], ys[valid]
    if len(camera_xyz) < min_points:
        return None, 0, None, None

    z_median = np.median(camera_xyz[:, 2])
    z_mad = np.median(np.abs(camera_xyz[:, 2] - z_median))
    depth_tolerance = max(z_tolerance_m, 3.0 * 1.4826 * z_mad)
    inliers = np.abs(camera_xyz[:, 2] - z_median) <= depth_tolerance
    camera_xyz = camera_xyz[inliers]
    xs, ys = xs[inliers], ys[inliers]
    if len(camera_xyz) < min_points:
        return None, len(camera_xyz), None, None

    center_camera = camera_xyz.mean(axis=0)
    center = transform_point(camera_to_table, center_camera)
    pixel_center = (int(round(xs.mean() + x0)), int(round(ys.mean() + y0)))
    return center, len(camera_xyz), pixel_center, mask * 255
