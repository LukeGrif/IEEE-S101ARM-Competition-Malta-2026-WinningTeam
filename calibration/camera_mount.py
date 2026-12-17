#!/usr/bin/env python3
"""MOUNTING THE CAMERA: is the ZED parallel to the table, and centred over the middle of the workspace? Live.

    cd calibration
    python camera_mount.py                 # the window; adjust the mount until both lines say OK
    python camera_mount.py --region 0.5    # the table plane from the middle half of the picture only
    python camera_mount.py --object cube_large    # another object in the middle (default: cylinder_large)

HOW THE ZED 2 SEES: the depth and the point cloud are the LEFT lens's (every depth pixel is the same pixel of the
left picture), and the camera's frame starts at the left lens: x to the right of the picture, y down, z straight out
of the lens. So "the camera's axis" is the LEFT lens's optical axis: it meets the picture at the principal point
(cx, cy from the ZED's calibration; close to, not exactly, the middle pixel), and the left lens is half the
baseline (printed at the start) to the left of the camera body's middle.

WHAT IT SHOWS (the window, and a line in the terminal every second):
  PARALLEL   the table's plane fitted (RANSAC) to the depth in the middle of the picture (--region): how far it
             is tilted from square to the lens, as the two things you adjust:
               left/right  the table at the picture's right edge is N mm nearer than at its left edge
               top/bottom  the table at the picture's bottom edge is N mm nearer than at its top edge
             (over the stretch of table the picture shows at those edges) and as angles; the lens's height over the
             table. OK when both are within --ok-deg (0.3 deg: ~3 mm over 60 cm).
             flatness: the plane fitted to each half of the picture apart (left / right, top / bottom): halves that
             disagree by more than ~0.5 deg mean the table sags or the depth is warped, and the tilt numbers can
             not be better than that.
  CENTRE     one of the game's objects stood upright in the middle of the workspace (--object, default the LARGE
             CYLINDER: 40 mm across, 66.7 mm high), found by its known size: its flat top in the depth, the patch
             66.7 mm (+-8) over the table plane about as big as its top; its centre taken straight down onto the
             table (its axis where it stands). Where that is from the lens's axis, in mm on the table, as "move the
             camera N mm towards the picture's right / bottom" (moving the camera that way brings the axis onto it).
             OK within --ok-mm (3 mm). Its height as the depth sees it is shown too: a check of the depth's scale
             (66.7 mm, within 3). Several such patches: the one nearest the picture's middle (left click: the one
             nearest the click; right click: back to the middle).
             Marks: green cross = the lens's axis (principal point), white + = the picture's middle pixel, blue o =
             the point straight below the lens (on the axis when parallel), orange x = straight below the camera
             body's middle, red o = the object.
  h          the height of everything over the fitted plane, as colours (the table flat, the object bright)

Keys: q / Esc ends, s saves the picture and the numbers (Game_01_Round_01_02_03/outputs/calibrate/
camera_mount_<time>.jpg / .yaml), h the height view on / off. Then the camera calibration from the tape
(calibrate.py step 3) MUST be run again: the camera has moved.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "Game_01_Round_01_02_03" / "outputs" / "calibrate"
SMOOTH = 10                  # the numbers shown are the median of the last this many frames
OBJECTS = HERE.parent / "Game_01_Round_01_02_03" / "models" / "objects"
TOP_BAND = 0.008             # [m] the target's top face: points within this of its height over the table ...
AREA_SHARE = (0.4, 1.6)      # ... covering this share of its real top's area (a part may have no depth)


def target(name):
    """The object stood in the middle of the workspace (models/objects/<name>.stl, standing on its base): its height
    and the area of its top [m, m^2] (its outline seen from above: a cylinder's disc, a prism's polygon)."""
    import cv2

    sys.path.insert(0, str(HERE.parent / "Game_01_Round_01_02_03" / "src"))
    from hardware.gripper import _stl_vertices

    path = OBJECTS / f"{name}.stl"
    if not path.is_file():
        raise SystemExit(f"no {path}: --object is one of " + ", ".join(sorted(p.stem for p in OBJECTS.glob("*.stl"))))
    v = _stl_vertices(path).astype(float)
    v = v / 1000.0 if np.ptp(v[:, 2]) > 1.0 else v
    hull = cv2.convexHull((v[:, :2] * 1e5).astype(np.float32))
    return {"name": name, "height": float(np.ptp(v[:, 2])), "area": float(cv2.contourArea(hull)) / 1e10,
            "width": float(max(np.ptp(v[:, 0]), np.ptp(v[:, 1])))}


# ---------------------------------------------------------------------------------------------- the maths
def fit_plane(xyz, iters=200, tol=0.004, seed=0):
    """The dominant plane in camera-frame points (RANSAC, then least squares on its inliers): (unit normal pointing
    AWAY from the camera, distance from the lens D, share of the points on it); the plane is a . p = D."""
    rng = np.random.default_rng(seed)
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = xyz[rng.choice(len(xyz), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        inl = np.abs(xyz @ n - n @ a) < tol
        if inl.sum() > best_n:
            best, best_n = inl, int(inl.sum())
    p = xyz[best]
    centre = p.mean(axis=0)
    n = np.linalg.eigh(np.cov((p - centre).T))[1][:, 0]     # the direction of least spread (3 x 3: fast)
    if n @ centre < 0:                         # away from the camera (the lens at the origin)
        n = -n
    return n, float(n @ centre), float(best.mean())


def ray(u, v, K):
    fx, fy, cx, cy = K
    return np.array([(u - cx) / fx, (v - cy) / fy, 1.0])


def on_plane(u, v, a, D, K):
    """Where the ray through pixel (u, v) meets the plane a . p = D (camera frame, m)."""
    r = ray(u, v, K)
    return r * (D / float(a @ r))


def angle_between(n1, n2):
    return math.degrees(math.acos(float(np.clip(abs(n1 @ n2), -1.0, 1.0))))


def region_box(shape, share):
    h, w = shape[:2]
    mx, my = int(w * (1 - share) / 2), int(h * (1 - share) / 2)
    return mx, my, w - mx, h - my


def analyse(cloud, K, shape, share=0.7, step=4, clicked=None, obj=None):
    """One frame: the plane, the tilt, the flatness and the target object (obj: target()). cloud: H x W x 3
    camera-frame points (m, NaN where no depth). Returns a dict (None when there is too little depth)."""
    h, w = shape[:2]
    x0, y0, x1, y1 = region_box(shape, share)
    pts = np.asarray(cloud[y0:y1:step, x0:x1:step, :3], float).reshape(-1, 3)
    ok = np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0.15) & (pts[:, 2] < 3.0)
    pts = pts[ok]
    if len(pts) < 200:
        return None
    a, D, share_on = fit_plane(pts)
    # flatness: each half apart
    us = np.arange(x0, x1, step)[None, :].repeat(len(range(y0, y1, step)), 0).ravel()[ok]
    vs = np.arange(y0, y1, step)[:, None].repeat(len(range(x0, x1, step)), 1).ravel()[ok]
    halves = {}
    for name, sel in (("left/right", us < (x0 + x1) / 2), ("top/bottom", vs < (y0 + y1) / 2)):
        if sel.sum() > 100 and (~sel).sum() > 100:
            halves[name] = angle_between(fit_plane(pts[sel], 100)[0], fit_plane(pts[~sel], 100)[0])
    # the tilt, as the table's distance at the region's edges (mid-height left / right, mid-width top / bottom)
    cx, cy = K[2], K[3]
    left, right = on_plane(x0, cy, a, D, K), on_plane(x1 - 1, cy, a, D, K)
    top, bottom = on_plane(cx, y0, a, D, K), on_plane(cx, y1 - 1, a, D, K)
    res = {"normal": a, "D": D, "on_plane": share_on, "halves": halves, "K": K, "shape": shape, "region": (x0, y0, x1, y1),
           "lr_mm": 1000 * (left[2] - right[2]), "lr_span_mm": 1000 * abs(right[0] - left[0]),
           "tb_mm": 1000 * (top[2] - bottom[2]), "tb_span_mm": 1000 * abs(bottom[1] - top[1]),
           "lr_deg": math.degrees(math.atan2(a[0], a[2])), "tb_deg": math.degrees(math.atan2(a[1], a[2])),
           "tilt_deg": math.degrees(math.acos(float(np.clip(a[2], -1, 1))))}
    # the axis on the table, and the point straight below the lens
    res["axis_point"] = on_plane(cx, cy, a, D, K)
    below = D * a
    res["below_px"] = (K[0] * below[0] / below[2] + cx, K[1] * below[1] / below[2] + cy)
    if obj is not None:
        res.update(find_target(cloud, K, shape, (x0, y0, x1, y1), a, D, obj, clicked, res["axis_point"]))
    return res


def find_target(cloud, K, shape, region, a, D, obj, clicked, axis_point):
    """The target object standing on the table: its TOP FACE in the depth, i.e. the points obj["height"] (+-TOP_BAND)
    over the plane, in one patch whose real area is about its top's (AREA_SHARE); of those the one nearest the click,
    else nearest the picture's middle. Its centre is the middle of those points taken straight down onto the table
    (along the plane's normal: the object's axis where it stands, however the camera looks at it). Returns target_*
    keys: the pixel, its offset from the lens's axis along the table [mm], its measured height and width [mm], how
    it was found. No such patch: the clicked pixel on the table, or nothing."""
    import cv2

    h, w = shape[:2]
    x0, y0, x1, y1 = region
    sub = np.asarray(cloud[y0:y1:2, x0:x1:2, :3], float)
    height = D - sub @ a                                           # [m] over the plane, towards the camera
    mask = np.isfinite(height) & (np.abs(height - obj["height"]) <= TOP_BAND)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    want = np.array(clicked, float) if clicked is not None else np.array([w / 2, h / 2])
    best, best_d, best_area = None, None, None
    for i in range(1, n):
        count = int(stats[i, cv2.CC_STAT_AREA])
        if count < 4:
            continue
        u, v = x0 + 2 * cents[i][0], y0 + 2 * cents[i][1]
        z = float(np.nanmedian(sub[labels == i][:, 2]))
        area = count * (2 * z / K[0]) * (2 * z / K[1])            # [m^2] each sample stands for 2 x 2 pixels
        if not AREA_SHARE[0] <= area / obj["area"] <= AREA_SHARE[1]:
            continue
        d = float(np.hypot(u - want[0], v - want[1]))
        if best is None or d < best_d:
            best, best_d, best_area = i, d, area
    out = {}
    if best is not None:
        sel = labels == best
        top = sub[sel]
        good = np.isfinite(top).all(axis=1)
        top = top[good]
        feet = top - ((top @ a) - D)[:, None] * a                  # straight down onto the table
        centre = np.median(feet, axis=0)
        u, v = x0 + 2 * cents[best][0], y0 + 2 * cents[best][1]
        out = {"target_px": (u, v), "target_height_mm": 1000 * float(np.median(height[sel][good])),
               "target_width_mm": 2000 * math.sqrt(best_area / math.pi),
               "target_how": "found" + (" near the click" if clicked is not None else "")}
    elif clicked is not None:
        centre = on_plane(clicked[0], clicked[1], a, D, K)
        out = {"target_px": (float(clicked[0]), float(clicked[1])), "target_how": "clicked (its top not found there)"}
    else:
        return {}
    off = centre - axis_point                                      # from the axis to the object, along the table
    out.update(target_dx_mm=1000 * float(off[0]), target_dy_mm=1000 * float(off[1]))
    return out


def spoken(name):
    """cylinder_large -> large cylinder"""
    parts = name.split("_")
    return " ".join(parts[-1:] + parts[:-1]) if parts[-1] in ("large", "small") else " ".join(parts)


def median_of(results):
    """The numbers of the last frames, each the median (the target only from the frames that found it)."""
    keys = ("D", "on_plane", "lr_mm", "lr_span_mm", "tb_mm", "tb_span_mm", "lr_deg", "tb_deg", "tilt_deg")
    last = dict(results[-1])
    last["halves"] = dict(last["halves"])
    for k in keys:
        last[k] = float(np.median([r[k] for r in results]))
    for k in ("left/right", "top/bottom"):
        vals = [r["halves"][k] for r in results if k in r["halves"]]
        if vals:
            last["halves"][k] = float(np.median(vals))
    found = [r for r in results if "target_dx_mm" in r]
    if found:                                  # a frame that missed it does not hide it
        for k in ("target_px", "target_how"):
            last[k] = found[-1][k]
        for k in ("target_dx_mm", "target_dy_mm", "target_height_mm", "target_width_mm"):
            vals = [r[k] for r in found if k in r]
            if vals:
                last[k] = float(np.median(vals))
    return last


def advice(r, ok_deg, ok_mm, obj=None):
    """The lines that say what to do: [(text, ok)]."""
    lines = []
    lr, tb = r["lr_mm"], r["tb_mm"]
    lr_ok, tb_ok = abs(r["lr_deg"]) <= ok_deg, abs(r["tb_deg"]) <= ok_deg
    lines.append((f"left/right: {'OK' if lr_ok else 'TILTED'} {r['lr_deg']:+.2f} deg - the table at the picture's "
                  f"{'right' if lr > 0 else 'left'} edge is {abs(lr):.0f} mm nearer (over {r['lr_span_mm']:.0f} mm)",
                  lr_ok))
    lines.append((f"top/bottom: {'OK' if tb_ok else 'TILTED'} {r['tb_deg']:+.2f} deg - the table at the picture's "
                  f"{'bottom' if tb > 0 else 'top'} edge is {abs(tb):.0f} mm nearer (over {r['tb_span_mm']:.0f} mm)",
                  tb_ok))
    flat = r["halves"]
    worst = max(flat.values()) if flat else 0.0
    lines.append((f"lens {1000 * r['D']:.0f} mm over the table; {100 * r['on_plane']:.0f} % of the depth on the plane; "
                  f"flatness: halves agree within {worst:.2f} deg" + ("" if worst <= 0.5 else " (WARPED or not flat)"),
                  worst <= 0.5))
    name = spoken((obj or {}).get("name", "object"))
    if "target_dx_mm" in r:
        dx, dy = r["target_dx_mm"], r["target_dy_mm"]
        ok = math.hypot(dx, dy) <= ok_mm
        lines.append((f"centre: {'OK' if ok else 'OFF'} - the {name} is {abs(dx):.1f} mm "
                      f"{'right' if dx > 0 else 'left'} and {abs(dy):.1f} mm {'down' if dy > 0 else 'up'} of the "
                      f"lens's axis in the picture: move the camera {abs(dx):.0f} mm towards the picture's "
                      f"{'right' if dx > 0 else 'left'}, {abs(dy):.0f} mm towards its {'bottom' if dy > 0 else 'top'}",
                      ok))
        if "target_height_mm" in r and obj:
            dh = r["target_height_mm"] - 1000 * obj["height"]
            lines.append((f"  the {name} seen {r['target_height_mm']:.1f} mm high (real {1000 * obj['height']:.1f}: "
                          f"the depth {'OK' if abs(dh) <= 3 else 'OFF'} by {dh:+.1f} mm), about "
                          f"{r['target_width_mm']:.0f} mm across (real {1000 * obj['width']:.0f}); {r['target_how']}",
                          abs(dh) <= 3))
        else:
            lines.append((f"  {r['target_how']}", True))
    else:
        lines.append((f"centre: no {name} found near the middle (stand it there, or click it in the window)", False))
    return lines


# ---------------------------------------------------------------------------------------------- the picture
def draw(frame, cloud, r, lines, baseline, show_height):
    import cv2

    h, w = frame.shape[:2]
    K = r["K"]
    if show_height:
        height = 1000 * (r["D"] - np.asarray(cloud[..., :3], float) @ r["normal"])
        vis = np.clip(128 + 6 * np.nan_to_num(height, nan=-21.0), 0, 255).astype(np.uint8)
        canvas = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
    else:
        canvas = frame.copy()
    x0, y0, x1, y1 = r["region"]
    cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), (200, 200, 200), 1)
    cx, cy = int(round(K[2])), int(round(K[3]))
    cv2.line(canvas, (0, cy), (w, cy), (0, 160, 0), 1)
    cv2.line(canvas, (cx, 0), (cx, h), (0, 160, 0), 1)
    cv2.drawMarker(canvas, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 40, 2)
    cv2.drawMarker(canvas, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 14, 1)
    bu, bv = (int(round(c)) for c in r["below_px"])
    cv2.circle(canvas, (bu, bv), 9, (255, 120, 0), 2)
    if baseline:                                       # straight below the camera body's middle
        z = r["axis_point"][2]
        cv2.drawMarker(canvas, (int(round(K[2] + K[0] * (baseline / 2) / z)), cy), (0, 140, 255), cv2.MARKER_TILTED_CROSS,
                       16, 2)
    if r.get("target_px") is not None:
        su, sv = (int(round(c)) for c in r["target_px"])
        cv2.circle(canvas, (su, sv), 12, (0, 0, 255), 2)
        cv2.arrowedLine(canvas, (cx, cy), (su, sv), (0, 0, 255), 1, tipLength=0.05)
    for i, (text, ok) in enumerate(lines):
        y = 26 + 24 * i
        cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
        cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0) if ok else (0, 0, 255), 1)
    return canvas


# ---------------------------------------------------------------------------------------------- the camera
def open_zed(args):
    import pyzed.sl as sl

    init = sl.InitParameters()
    init.camera_resolution = getattr(sl.RESOLUTION, args.resolution)
    init.depth_mode = getattr(sl.DEPTH_MODE, args.depth_mode)
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE      # x right, y down, z out of the left lens
    zed = sl.Camera()
    status = zed.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        raise SystemExit(f"Could not open the ZED: {status}")
    info = zed.get_camera_information()
    conf = getattr(info, "camera_configuration", info)
    cal = conf.calibration_parameters
    left = cal.left_cam
    K = (float(left.fx), float(left.fy), float(left.cx), float(left.cy))
    try:
        baseline = abs(float(cal.get_camera_baseline()))     # in coordinate_units: m
    except Exception:                                         # noqa: BLE001
        baseline = None
    res = conf.resolution
    print(f"ZED: {getattr(info, 'camera_model', 'ZED')}, serial {getattr(info, 'serial_number', '?')}, "
          f"{res.width} x {res.height}, depth {args.depth_mode}")
    print(f"  the depth is the LEFT lens's; principal point (the lens's axis) cx {K[2]:.1f}, cy {K[3]:.1f} px "
          f"(the middle pixel: {res.width / 2:.1f}, {res.height / 2:.1f}); fx {K[0]:.1f} px")
    if baseline:
        print(f"  baseline {1000 * baseline:.1f} mm: the left lens is {500 * baseline:.1f} mm left of the camera "
              f"body's middle (seen from behind it, looking where it looks)")
    return zed, K, baseline


def main(argv=None):
    import cv2

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resolution", default="HD720", choices=["HD2K", "HD1080", "HD720", "VGA"])
    ap.add_argument("--depth-mode", default="NEURAL", choices=["NEURAL", "ULTRA", "QUALITY", "PERFORMANCE"],
                    help="as the tape step (calibrate.py step 3) uses: NEURAL")
    ap.add_argument("--region", type=float, default=0.7,
                    help="the share of the picture (each way, centred) the table's plane is fitted in (default 0.7: "
                         "leave out the edges, where the arms and the frame may be)")
    ap.add_argument("--ok-deg", type=float, default=0.3, help="parallel within this [deg]")
    ap.add_argument("--ok-mm", type=float, default=3.0, help="centred within this [mm]")
    ap.add_argument("--object", default="cylinder_large",
                    help="the object stood in the middle of the workspace (models/objects/<name>.stl; default "
                         "cylinder_large: 40 mm across, 66.7 mm high)")
    args = ap.parse_args(argv)
    obj = target(args.object)

    import pyzed.sl as sl

    zed, K, baseline = open_zed(args)
    image, cloud_mat, rt = sl.Mat(), sl.Mat(), sl.RuntimeParameters()
    state = {"click": None, "height": False}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = (x, y)
            history.clear()
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["click"] = None
            history.clear()

    name = f"camera mount (q: end, s: save, h: heights, click: the {spoken(obj['name'])})"
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(name, 1280, 720)
    cv2.setMouseCallback(name, on_mouse)
    history, printed, last = [], 0.0, None
    try:
        while True:
            if zed.grab(rt) != sl.ERROR_CODE.SUCCESS:
                if (cv2.waitKey(5) & 0xFF) in (ord("q"), 27):
                    break
                continue
            zed.retrieve_image(image, sl.VIEW.LEFT)
            zed.retrieve_measure(cloud_mat, sl.MEASURE.XYZRGBA)
            frame = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)
            cloud = np.asarray(cloud_mat.get_data()[:, :, :3], np.float32)
            r = analyse(cloud, K, frame.shape, args.region, clicked=state["click"], obj=obj)
            if r is None:
                canvas = frame.copy()
                cv2.putText(canvas, "too little depth in the middle of the picture", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                history = (history + [r])[-SMOOTH:]
                last = median_of(history)
                last["target_name"] = obj["name"]
                lines = advice(last, args.ok_deg, args.ok_mm, obj)
                canvas = draw(frame, cloud, last, lines, baseline, state["height"])
                if time.monotonic() - printed >= 1.0:
                    printed = time.monotonic()
                    print(" | ".join(t.split(" - ")[0] if " - " in t else t for t, _ in lines[:2]) + " | "
                          + lines[3][0][:90])
            cv2.imshow(name, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("h"):
                state["height"] = not state["height"]
            if key == ord("s") and last is not None:
                save(canvas, last, baseline, args)
    finally:
        zed.close()
        cv2.destroyAllWindows()
    print("Done. The camera moved: run the camera calibration from the tape again (calibrate.py step 3).")


def save(canvas, r, baseline, args):
    import cv2
    import yaml

    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"camera_mount_{time.strftime('%Y%m%d_%H%M%S')}"
    cv2.imwrite(str(stem.with_suffix(".jpg")), canvas)
    data = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "resolution": args.resolution, "depth_mode": args.depth_mode,
            "principal_point_px": [round(r["K"][2], 1), round(r["K"][3], 1)],
            "baseline_mm": None if baseline is None else round(1000 * baseline, 1),
            "lens_height_mm": round(1000 * r["D"], 1),
            "tilt_deg": {"left_right": round(r["lr_deg"], 3), "top_bottom": round(r["tb_deg"], 3),
                         "total": round(r["tilt_deg"], 3)},
            "edge_difference_mm": {"left_right": round(r["lr_mm"], 1), "top_bottom": round(r["tb_mm"], 1)},
            "flatness_deg": {k: round(v, 3) for k, v in r["halves"].items()},
            "target": None if "target_dx_mm" not in r else
            {"object": r.get("target_name"), "from_axis_mm": {"picture_right": round(r["target_dx_mm"], 1),
                                                              "picture_down": round(r["target_dy_mm"], 1)},
             "seen_height_mm": None if "target_height_mm" not in r else round(r["target_height_mm"], 1)}}
    stem.with_suffix(".yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"saved {stem}.jpg / .yaml")


if __name__ == "__main__":
    sys.exit(main())
