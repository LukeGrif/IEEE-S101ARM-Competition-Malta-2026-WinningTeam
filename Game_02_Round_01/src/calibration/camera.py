"""The camera calibration: where the ZED is over the table, from the black tape around the working area. calibrate.py
(in the game folder) runs calibrate_from_tape(); the result is config/calibration/camera.yaml.

The TABLE frame, shared by both arms: origin on the table halfway between the two arms' shoulder pan axes;
x forward (the way both arms face), y to the left (seen from behind the arms), z up; metres. Each arm's own base
frame has the same axes, with its origin under its shoulder pan axis (config/arms.yaml "base" of each follower).

config/calibration/camera.yaml:
    camera_to_table    4 x 4: ZED left camera (IMAGE frame: x right, y down, z forward) -> TABLE frame, metres
    camera             when, how and how well it was fitted
    table_z            the table's height in the TABLE frame (m)
    tape               the taped area the fit was made with (config/calibrate.yaml "area")

The fit: the table plane from the ZED point cloud fixes the camera's tilt and height (thousands of points); the
black tape, whose rectangle is known in the TABLE frame, fixes its turn about z and its position (fit_tape). Which
way the camera looks does not matter. The picture of each run goes to outputs/calibrate/.

Other modules import this one for camera_to_table(): it runs nothing on import.
"""
import math
import time

import numpy as np

from core import config
from core.paths import CALIBRATE_FILE, CAMERA_CALIBRATION_FILE, OUTPUTS

FILE = CAMERA_CALIBRATION_FILE
COMMENT = """The camera calibration: written by `python calibrate.py`; do not edit by hand.
camera_to_table: 4 x 4, ZED left camera (x right, y down, z forward) -> TABLE frame (config/arms.yaml), metres.
camera: when, how and how well it was fitted. tape: the taped area the fit was made with."""


def load():
    """camera.yaml as a dict ({} when there is none); a copy, safe to change."""
    return config.load_copy(FILE, {}, required=False)


def save(data):
    """Write camera.yaml (atomically)."""
    data.setdefault("table_z", 0.0)
    config.save(FILE, _plain(data), comment=COMMENT)


def _plain(value):
    """numpy arrays and numbers -> plain lists and floats, so the YAML stays readable."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def update(**sections):
    """Merge sections into camera.yaml and save."""
    data = load()
    for k, v in sections.items():
        if isinstance(v, dict) and isinstance(data.get(k), dict):
            data[k].update(v)
        else:
            data[k] = v
    save(data)
    return data



def camera_to_table():
    """The 4 x 4 camera -> TABLE matrix, or None."""
    m = load().get("camera_to_table")
    return None if m is None else np.array(m, float)


def settings():
    """config/calibrate.yaml: the taped area, the image region of the table, how the tape is found."""
    return config.load(CALIBRATE_FILE)


# ---------------------------------------------------------------------------------------------- the table plane
def fit_plane(xyz, iters=300, tol=0.004, seed=0):
    """The dominant plane (the table) in camera-frame points: RANSAC, then least squares on its inliers.
    Returns (unit normal pointing towards the camera, offset d with n . p = d)."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        a, b, c = xyz[rng.choice(len(xyz), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs(xyz @ n - n @ a) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    p = xyz[best]
    centre = p.mean(axis=0)
    n = np.linalg.svd(p - centre)[2][2]
    if n @ (-centre) < 0:          # towards the camera (the camera is at the origin)
        n = -n
    return n, float(n @ centre), float(best.mean())


def rotation_to_z(n):
    """The rotation that turns unit vector n onto +z."""
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(n, z), float(n @ z)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1 / (1 + c))


def table_points(cloud, step=6, roi=None):
    """Camera-frame points sampled from the cloud (inside roi = (x, y, w, h) if given), for the plane fit."""
    h, w = cloud.shape[:2]
    x0, y0, rw, rh = roi if roi is not None else (0, 0, w, h)
    pts = np.asarray(cloud[y0:y0 + rh:step, x0:x0 + rw:step, :3], float).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0.2) & (pts[:, 2] < 2.0)]
    return pts



def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------------------------- the camera
def open_zed(serial=None):
    """The ZED (the first one, or the one with this serial number), opened as the fit needs it."""
    import pyzed.sl as sl

    init = sl.InitParameters()
    init.camera_resolution = sl.RESOLUTION.HD720
    init.depth_mode = sl.DEPTH_MODE.NEURAL
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
    if serial is not None:
        init.set_from_serial_number(serial)
    zed = sl.Camera()
    status = zed.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        raise SystemExit(f"Could not open ZED camera: {status}")
    return zed



def grab(zed, frames=10):
    """(the last BGR frame, its point cloud (camera frame, H x W x 3)) after `frames` frames."""
    import cv2
    import pyzed.sl as sl

    image, cloud_mat, rt = sl.Mat(), sl.Mat(), sl.RuntimeParameters()
    for _ in range(5):
        zed.grab(rt)
    frame, cloud, n = None, None, 0
    while n < frames:
        if zed.grab(rt) != sl.ERROR_CODE.SUCCESS:
            continue
        n += 1
        zed.retrieve_image(image, sl.VIEW.LEFT)
        zed.retrieve_measure(cloud_mat, sl.MEASURE.XYZRGBA)
        frame = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)
        cloud = np.array(cloud_mat.get_data()[:, :, :3], np.float32)
    return frame, cloud


def plane_of(cloud, r=None):
    """The table plane in the camera frame: (normal, d), from the cloud inside the image region r
    (config/calibrate.yaml "roi": x, y, w, h in pixels of an image of ref_size)."""
    roi = None
    if r:
        sx, sy = cloud.shape[1] / r.get("ref_size", [cloud.shape[1]])[0], cloud.shape[0] / r.get("ref_size", [0, cloud.shape[0]])[1]
        roi = (round(r["x"] * sx), round(r["y"] * sy), round(r["w"] * sx), round(r["h"] * sy))
    n, d, share = fit_plane(table_points(cloud, roi=roi))
    print(f"table plane: {100 * share:.0f} % of the points within 4 mm of it")
    return n, d


# ---------------------------------------------------------------------------------------------- black tape
def tape_model(size, near, tape, side="in"):
    """The taped working area in the TABLE frame: (centre-line rectangle corners (4 x 2), its half width).
    size = (across along y, forward along x) [m]; near = x of the near edge; side "in": size and near are to the
    tape's OUTER edge (the lab's measurements), "out": to its inner edge."""
    across, depth = size
    if side == "in":
        x0, x1, half_y = near + tape / 2, near + depth - tape / 2, across / 2 - tape / 2
    else:
        x0, x1, half_y = near - tape / 2, near + depth + tape / 2, across / 2 + tape / 2
    corners = np.array([[x0, -half_y], [x0, half_y], [x1, half_y], [x1, -half_y]], float)
    return corners, tape / 2


def _closest_on_rectangle(points, corners):
    """For each 2-D point, the closest point on the rectangle's outline (corners in order) and the distance."""
    best_d, best_p = np.full(len(points), np.inf), np.zeros_like(points)
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        ab = b - a
        t = np.clip(((points - a) @ ab) / (ab @ ab), 0.0, 1.0)
        q = a + t[:, None] * ab
        d = np.linalg.norm(points - q, axis=1)
        closer = d < best_d
        best_d[closer], best_p[closer] = d[closer], q[closer]
    return best_p, best_d


def _rigid_2d(src, dst):
    """yaw, t with dst ~ R(yaw) src + t (least squares)."""
    sc, dc = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - sc, dst - dc
    yaw = math.atan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    return yaw, dc - R @ sc


def fit_tape(frame, cloud, plane, model, prior=None, flip=False, dark=None, table_z=0.0, log=print, thin_width=0.018,
             keep_out=(), keep_out_radius=0.18, coarse=True):
    """camera -> TABLE (4 x 4) from the black tape around the working area.

    The table plane fixes the camera's tilt and height. The tape pixels are the dark pixels lying ON that plane (within
    8 mm: black objects standing on the table are left out); in the plane's 2-D frame they are fitted to the tape's
    known centre line (tape_model) by trimmed ICP, starting from their minimum-area rectangle with its long side on the
    80 cm side. The rectangle looks the same turned 180 deg: prior (an earlier camera -> TABLE) picks the turn, else
    the camera is taken to be in front of the area (beyond its far side), and flip turns it the other way.
    Returns (T, report dict)."""
    import cv2

    corners, half = model
    n, d = plane
    R1 = rotation_to_z(n)
    h, w = cloud.shape[:2]
    xyz = np.asarray(cloud[..., :3], float).reshape(-1, 3)
    ok = np.isfinite(xyz).all(axis=1)
    height = np.full(len(xyz), np.inf)
    height[ok] = xyz[ok] @ n - d                          # above the table, towards the camera
    on_table = (np.abs(height) < 0.008).reshape(h, w)
    value = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 2].astype(float)
    threshold = dark if dark is not None else 0.5 * float(np.median(value[on_table])) if on_table.any() else 60.0
    mask = (on_table & (value < threshold)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        raise RuntimeError(f"no dark pixels on the table (threshold {threshold:.0f}): is the tape in view?")
    # only specks are dropped here (the thin-line test below leaves out wide dark patches); a rule relative to the
    # biggest patch dropped the tape's pieces whenever a big shadow or dark surface was in view
    keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 30]
    mask = np.isin(labels, keep).astype(np.uint8)
    flat = (xyz @ R1.T)[:, :2]                             # the plane's 2-D frame (z dropped)
    dark_index = np.flatnonzero(mask.reshape(-1))
    pts = flat[dark_index]
    # Keep only THIN dark lines, measured on the table (top-down, 4 mm cells): the tape is a 1.8 cm band, while
    # shadows, dark surfaces past the tape and dark things lying flat are wide patches. A patch that survives an
    # opening with a square wider than 2 x the tape is wide, and is left out.
    cell = 0.004
    k = max(3, int(round(2 * thin_width / cell)) | 1)
    # an empty margin round the grid: OpenCV's erosion takes outside the border as filled, which made the outermost
    # tape (always on the border) look wide and left it out
    lo = pts.min(axis=0) - (k + 4) * cell
    ij = np.floor((pts - lo) / cell).astype(int)
    grid = np.zeros((ij[:, 1].max() + k + 5, ij[:, 0].max() + k + 5), np.uint8)
    grid[ij[:, 1], ij[:, 0]] = 1
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))   # holes between sparse points
    wide = cv2.morphologyEx(grid, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    wide = cv2.dilate(wide, np.ones((5, 5), np.uint8))
    thin = wide[ij[:, 1], ij[:, 0]] == 0
    dropped = 1 - thin.mean()
    pts = pts[thin]
    pix = dark_index[thin]                                 # each point's pixel (flat index), for the picture
    left_out = {"wide": dark_index[~thin], "arms": np.zeros(0, int), "far": np.zeros(0, int)}
    mask = np.zeros(h * w, np.uint8)
    mask[dark_index[thin]] = 1
    mask = mask.reshape(h, w)
    if len(pts) < 200:
        raise RuntimeError("no thin dark lines on the table after leaving out wide dark patches: is the tape in view?")
    if len(pts) > 40000:
        pick = np.random.default_rng(0).choice(len(pts), 40000, replace=False)
        pts, pix = pts[pick], pix[pick]
    log(f"tape: {len(pts)} dark points on the table (brightness < {threshold:.0f}); {100 * dropped:.0f} % of the dark "
        f"points were in wide dark patches (shadows, dark surfaces) and left out")

    def rot(a):
        return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

    def wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    if prior is not None:                                  # where an earlier calibration puts the tape
        M = prior[:3, :3] @ R1.T
        yaw_prior = math.atan2(M[1, 0], M[0, 0])
        t_prior = prior[:2, 3] + M[:2, 2] * d
        _, dist = _closest_on_rectangle(pts @ rot(yaw_prior).T + t_prior, corners)
        if (dist < 0.12).sum() > 0.3 * len(pts):
            left_out["far"] = pix[dist >= 0.12]
            pts, pix = pts[dist < 0.12], pix[dist < 0.12]  # only near where the tape was: other dark things left out
        if len(keep_out):
            # around the arms (their bases in config/arms.yaml): their black cables and the thin shadows of their links look
            # like tape; the tape has plenty of length away from them
            where = pts @ rot(yaw_prior).T + t_prior
            away = np.all([np.hypot(*(where - c).T) > keep_out_radius for c in keep_out], axis=0)
            if away.sum() > 0.3 * len(pts):
                log(f"tape: {100 * (1 - away.mean()):.0f} % of the dark points were within "
                    f"{100 * keep_out_radius:.0f} cm of an arm's base and left out")
                left_out["arms"] = pix[~away]
                pts, pix = pts[away], pix[away]
    centre_model = corners.mean(axis=0)
    (cx, cy), (sw, sh), ang = cv2.minAreaRect(pts.astype(np.float32))
    long_dir = math.radians(ang) if sw >= sh else math.radians(ang) + math.pi / 2
    candidates = []
    for k in (0, 1):                                       # the long side onto the TABLE y axis, both ways round
        yaw = wrap(math.pi / 2 - long_dir + k * math.pi)
        candidates.append((yaw, centre_model - rot(yaw) @ np.array([cx, cy])))
    if prior is not None:
        candidates.sort(key=lambda c: abs(wrap(c[0] - yaw_prior)))      # the turn closest to the prior first
    else:
        candidates.sort(key=lambda c: -c[1][0])            # the camera (plane-frame origin) in front of the area
    yaw, t = candidates[1 if flip else 0]

    # Coarse search of the shift: with a side hidden (or in shadow) the rectangle around the visible tape is off by
    # up to half the missing side, and ICP from there can lock the near / far sides on while the position along them
    # stays wrong. Try every shift within +-25 cm (1 cm steps; then +-1 cm in 2 mm) and keep the one that puts the
    # most points on the tape band.
    sample = pts[np.random.default_rng(1).choice(len(pts), min(len(pts), 3000), replace=False)]
    for span, step in ((0.25, 0.01), (0.012, 0.002)) if coarse else ((0.012, 0.002),):
        placed = sample @ rot(yaw).T + t
        best = (-1, 0.0, 0.0)
        for dx in np.arange(-span, span + 1e-9, step):
            for dy in np.arange(-span, span + 1e-9, step):
                _, dist = _closest_on_rectangle(placed + [dx, dy], corners)
                score = int((dist <= half + 0.004).sum())
                if score > best[0]:
                    best = (score, dx, dy)
        t = t + [best[1], best[2]]

    gate = 0.05
    for _ in range(40):                                    # trimmed ICP onto the tape's centre line
        target, dist = _closest_on_rectangle(pts @ rot(yaw).T + t, corners)
        use = dist < gate
        if use.sum() < 50:
            raise RuntimeError("the dark points do not fit the tape rectangle (check the size options and the picture)")
        yaw, t = _rigid_2d(pts[use], target[use])
        gate = max(half + 0.006, 0.7 * gate)
    moved = pts @ rot(yaw).T + t
    _, dist = _closest_on_rectangle(moved, corners)
    inside = dist <= half + 0.003
    outside = np.maximum(dist - half, 0.0)[dist < 0.05]
    seen, centring = [], []                                # per side: how much has tape points; how centred they are
    middle = corners.mean(axis=0)
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        ab = b - a
        along = ((moved - a) @ ab) / (ab @ ab)
        normal = np.array([ab[1], -ab[0]]) / np.linalg.norm(ab)
        if normal @ ((a + b) / 2 - middle) < 0:
            normal = -normal                               # pointing out of the area
        signed = (moved - a) @ normal                      # across the tape: 0 = its centre line, + = outwards
        on = (np.abs(signed) <= half + 0.003) & (along >= 0) & (along <= 1)
        seen.append(len(np.unique((along[on] * 50).astype(int).clip(0, 49))) / 50)
        band = (np.abs(signed) <= half + 0.008) & (along >= 0) & (along <= 1)
        # with the fit right, the tape's points spread evenly across the band: their mean offset is ~0
        centring.append(1000 * float(np.mean(signed[band])) if band.sum() >= 50 else float("nan"))
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rz @ R1
    T[:2, 3] = t
    T[2, 3] = table_z - d
    report = {"points": int(len(pts)), "on_tape_share": float(inside.mean()),
              "outside_rms_mm": float(1000 * np.sqrt(np.mean(outside ** 2))) if len(outside) else float("nan"),
              "sides_seen": [round(v, 2) for v in seen], "threshold": threshold, "mask": mask,
              "centring_mm": [round(v, 1) for v in centring],
              "pixels": {"tape": pix[inside], "clutter": pix[~inside], **left_out}, "shape": (h, w)}
    return T, report


def project_table_points(T, intrinsics, table_xyz):
    """Pixels (N x 2) of TABLE-frame points for a camera -> TABLE matrix T and fx, fy, cx, cy."""
    fx, fy, cx, cy = intrinsics
    cam = (np.asarray(table_xyz, float) - T[:3, 3]) @ T[:3, :3]     # inverse of x_table = R x_cam + t
    return np.column_stack((fx * cam[:, 0] / cam[:, 2] + cx, fy * cam[:, 1] / cam[:, 2] + cy))



TAPE_COLOURS = {"tape": (60, 220, 60), "clutter": (40, 40, 255), "wide": (0, 150, 255), "arms": (255, 120, 0),
                "far": (160, 160, 160)}          # BGR: green, red, orange, blue, grey


def tape_verdict(rep):
    """Good: 3+ sides seen (30 %+ of their length) and on each the fitted band within 2.5 mm of the tape's centre."""
    centring = [abs(v) for v, seen in zip(rep["centring_mm"], rep["sides_seen"]) if seen >= 0.3 and np.isfinite(v)]
    return len(centring) >= 3 and max(centring) <= 2.5


def width_hint(rep):
    """Opposite sides both pushed out (or in) by about the same: the tape's real size differs from the settings'."""
    c, seen = rep["centring_mm"], rep["sides_seen"]
    for i, j, name, k in ((1, 3, "across (left / right)", 0), (0, 2, "forward (near / far)", 1)):
        if seen[i] >= 0.3 and seen[j] >= 0.3 and np.isfinite(c[i]) and np.isfinite(c[j]) and c[i] * c[j] > 0 \
                and min(abs(c[i]), abs(c[j])) >= 1.0:
            print(f"  note: both {name} sides sit {'outside' if c[i] > 0 else 'inside'} the model: the tape is about "
                  f"{abs(c[i] + c[j]):.0f} mm {'wider' if c[i] > 0 else 'narrower'} {name.split()[0]} than "
                  f"config/calibrate.yaml area.size says (or the camera's scale is off by "
                  f"~{100 * abs(c[i] + c[j]) / 1000 / 0.8:.1f} %)")


def draw_tape_view(frame, cloud, T, model, rep, status=None):
    """The camera image with every dark pixel coloured by what the fit did with it (TAPE_COLOURS), the fitted tape's
    outer (red) and inner (magenta) edges, and each side's name, coverage and centring."""
    import cv2

    from perception.camera import intrinsics_from_cloud

    corners, half = model
    img = (0.75 * frame).astype(np.uint8)
    flat = img.reshape(-1, 3)
    for kind in ("far", "wide", "arms", "clutter", "tape"):
        index = rep["pixels"][kind]
        if len(index):
            flat[index] = TAPE_COLOURS[kind]
    img = flat.reshape(frame.shape)
    intr = intrinsics_from_cloud(np.asarray(cloud[..., :3], float))
    for grow, colour in ((half, (0, 0, 255)), (-half, (255, 0, 255))):
        c = corners + np.sign(corners - corners.mean(axis=0)) * grow
        px = project_table_points(T, intr, np.c_[c, np.zeros(4)])
        cv2.polylines(img, [np.rint(px).astype(np.int32)], True, colour, 2)
    names = ("near", "left", "far", "right")
    for k, (a, b) in enumerate(zip(corners, np.roll(corners, -1, axis=0))):
        px = project_table_points(T, intr, [[*(a + b) / 2, 0.0]])[0]
        c = rep["centring_mm"][k]
        text = f"{names[k]} {100 * rep['sides_seen'][k]:.0f}% " + ("" if not np.isfinite(c) else f"{c:+.1f}mm")
        org = tuple(np.rint(px + [-60, -12]).astype(int))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(img, (org[0] - 3, org[1] - th - 4), (org[0] + tw + 3, org[1] + 5), (0, 0, 0), -1)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    legend = [("tape used", "tape"), ("other thin dark (not tape)", "clutter"), ("wide dark patch, left out", "wide"),
              ("near an arm, left out", "arms"), ("far from the tape, left out", "far")]
    for i, (label, kind) in enumerate(legend):
        y = 24 + 22 * i
        cv2.rectangle(img, (10, y - 12), (26, y + 2), TAPE_COLOURS[kind], -1)
        cv2.putText(img, label, (34, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    good = tape_verdict(rep)
    lines = [("GOOD fit" if good else "POOR fit") + f": {100 * rep['on_tape_share']:.0f}% of the dark points on the tape"]
    if status:
        lines.append(status)
    for i, line in enumerate(lines):
        y = img.shape[0] - 14 - 24 * (len(lines) - 1 - i)
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 255, 80) if good and i == 0 else
                    (80, 80, 255) if i == 0 else (255, 255, 255), 2)
    return img



def calibrate_from_tape():
    """The camera calibration from the black tape around the working area (see fit_tape): look, fit, show the picture
    of the fit, ask, save config/calibration/camera.yaml. f at the question turns the fit 180 deg (near / far sides
    swapped) and fits again."""
    import cv2

    from core import arms as arm_config

    s = settings()
    area = s["area"]
    model = tape_model(area["size"], area["near"], area["tape"], area["side"])
    corners = model[0]
    print(f"Tape centre line (TABLE frame): x {100 * corners[0, 0]:.1f} .. {100 * corners[2, 0]:.1f} cm, "
          f"y {100 * corners[0, 1]:+.1f} .. {100 * corners[1, 1]:+.1f} cm, tape {100 * area['tape']:.1f} cm wide "
          "(config/calibrate.yaml area)")
    zed = open_zed()
    try:
        frame, cloud = grab(zed, s["frames"])
    finally:
        zed.close()
    plane = plane_of(cloud, s.get("roi"))
    prior = camera_to_table()
    if prior is not None:
        print("using the current calibration to tell the near side from the far side")
    bases = [[b["x"], b["y"]] for b in arm_config.bases().values()] if s["keep_out"] > 0 else []
    flip = False
    while True:
        T, rep = fit_tape(frame, cloud, plane, model, prior=prior, flip=flip, dark=s.get("dark"),
                          table_z=load().get("table_z", 0.0), thin_width=area["tape"], keep_out=bases,
                          keep_out_radius=s["keep_out"])
        print(f"fit: {100 * rep['on_tape_share']:.0f} % of the dark points on the tape band; points off the band "
              f"{rep['outside_rms_mm']:.1f} mm rms; sides seen (near, left, far, right): "
              + ", ".join(f"{100 * v:.0f} %" for v in rep["sides_seen"]))
        if prior is not None:
            moved = 1000 * np.linalg.norm(prior[:3, 3] - T[:3, 3])
            turned = np.degrees(np.arccos(np.clip((np.trace(prior[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1)))
            print(f"compared with the current calibration: camera {moved:.0f} mm, {turned:.1f} deg apart")
        img = draw_tape_view(frame, cloud, T, model, rep)
        path = OUTPUTS / "calibrate" / "tape.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img)
        print(f"Picture: {path}")
        good = tape_verdict(rep)
        print("tape centring per side (mm; 0 = the fitted band sits exactly on the tape): "
              + ", ".join("-" if not np.isfinite(v) else f"{v:+.1f}" for v in rep["centring_mm"]))
        width_hint(rep)
        print("The picture is open: green = tape used, red = other thin dark things, orange = wide dark patches left "
              "out, blue = left out near the arms. Any key closes it.")
        cv2.imshow("tape fit", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        if good:
            print("The fit looks good: the fitted tape sits on the real tape on 3+ sides (within 2.5 mm).")
            if rep["on_tape_share"] < 0.8:
                print(f"  ({100 * (1 - rep['on_tape_share']):.0f} % of the dark points are other thin dark things; "
                      "they were left out of the fit, but check the picture.)")
            question = "Save to camera.yaml? [Y/n, f = near / far swapped: fit again turned 180 deg] "
        else:
            print("WARNING: the fit looks POOR (want 3+ sides seen and each within 2.5 mm of the tape's centre). Look "
                  "at the picture: the tape fully in view? Something else dark and thin near the tape (cables, "
                  "shadows)? In config/calibrate.yaml try a lower `dark` (e.g. 50) or a bigger `keep_out`. Not saving "
                  "is recommended.")
            question = "Save anyway? [y/N, f = near / far swapped: fit again turned 180 deg] "
        answer = input(question).strip().lower()
        if answer == "f":
            flip = not flip
            continue
        if answer in (("", "y", "yes") if good else ("y", "yes")):
            data = load()
            data.pop("camera_to_base", None)
            save(data)
            update(camera_to_table=T.tolist(),
                   camera={"updated": stamp(), "method": "tape (black tape around the working area + table plane)",
                           "residual_mm": rep["outside_rms_mm"], "serial": None},
                   tape={"size": list(area["size"]), "near": area["near"], "width": area["tape"],
                         "side": area["side"]})
            print(f"Saved {FILE}.")
        else:
            print("Not saved: config/calibration/camera.yaml is as it was.")
        return
