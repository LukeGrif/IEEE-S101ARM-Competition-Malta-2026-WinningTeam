"""Is this object really a cylinder or a pentagonal prism lying on its side? (shape sorting: its bin depends on it)

    found = check(name, polygon, cam, height)   # None: what YOLO says, standing; else {"name", "size", "xy", ...}

YOLO was trained on the objects standing up. A cylinder or a pentagonal prism lying on its side looks like a box from
above: it is often called a cube, or the one is taken for the other. But a cube is the same whichever face it stands
on (30 or 40 mm in every direction), and a lying cylinder is longer and narrower than a lying prism (66.7 x 40
against 53 x 47 mm; 50 x 30 against 40 x 35). So every cube, cylinder and prism YOLO finds is MEASURED:

    its outline     its mask's outline, cast onto the table along the camera's rays: the object's base plus its
                    top and sides seen past it (the parallax), so it holds the object's three dimensions;
    its height      the top of the depth points inside the mask over the table (top_height), when there are enough.

Each object it could be (models, from the STLs) is laid on the table where the mask is, turned and moved until its
own outline, cast the same way, covers the mask's as well as it can (fit: the overlap, intersection over union):
    standing    what YOLO says it is, of each size (a cube; a cylinder or a prism upright);
    lying       a cylinder of each size on its round side, a pentagonal prism of each size on one of its flat sides.
It is a lying object only when the best lying one covers the mask clearly better than every standing one (`margin`
for a "cube"; `margin_named` when YOLO itself says cylinder or prism) and well enough (`min_overlap`); two cubes run
together in one mask stay cubes. WHICH lying object: the one that covers the mask best, whatever YOLO called it. A
height that does not agree with a model's counts against it. Everything here is in the TABLE frame.
"""
from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

MM = 1000.0
QUICK = 0.72             # a model whose outline's area is under this share of the mask's (or the reverse) is not fitted
DEFAULTS = {"margin": 0.04, "min_overlap": 0.84, "height_weight": 20.0, "height_slack": 0.005, "min_points": 30,
            "margin_named": 0.07,
            "top_quantile": 0.9}


@lru_cache(maxsize=1)
def models():
    """The objects a detection may be: [(name, size, lying, corners N x 3 [m] (on the table, centred), height,
    turn [deg]: the angle after which it looks the same from above)]. Standing (lying False): the cube of each size
    (any way up), the cylinder and the pentagonal prism of each size upright. Lying: the cylinder of each size on
    its round side (along x) and the pentagonal prism on a flat side."""
    from hardware.gripper import object_height, object_width
    from perception.detection import OBJECT_SIZES
    from planning.footprints import stl_outline

    out = []
    for size, stl in OBJECT_SIZES.get("cube", {}).items():
        side = object_height(stl)
        out.append(("cube", size, False, np.array([[x, y, z] for x in (-side / 2, side / 2)
                                                    for y in (-side / 2, side / 2) for z in (0.0, side)]), side, 90.0))
    ring = np.linspace(0.0, 2 * math.pi, 32, endpoint=False)
    for size, stl in OBJECT_SIZES.get("cylinder", {}).items():
        length, r = object_height(stl), object_width(stl) / 2
        out.append(("cylinder", size, True, np.array([[x, r * math.cos(t), r + r * math.sin(t)]
                                                       for x in (-length / 2, length / 2) for t in ring]),
                    2 * r, 180.0))
        out.append(("cylinder", size, False, np.array([[r * math.cos(t), r * math.sin(t), z]
                                                        for z in (0.0, length) for t in ring]), length, 22.5))
    for size, stl in OBJECT_SIZES.get("hexagonal", {}).items():       # the rules' "hexagonal prism": a pentagon
        outline, face = stl_outline(stl, 72.0)
        a = math.radians(face)                                     # that face down: its normal becomes -z
        normal, along = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        y, z = outline @ along, -(outline @ normal)
        y, z, length = y - (y.min() + y.max()) / 2, z - z.min(), object_height(stl)
        out.append(("hexagonal", size, True, np.array([[x, yy, zz] for x in (-length / 2, length / 2)
                                                        for yy, zz in zip(y, z)]), float(z.max()), 180.0))
        out.append(("hexagonal", size, False, np.array([[px, py, zz] for zz in (0.0, length) for px, py in outline]),
                    length, 72.0))
    return out


def cast(corners, xy, yaw, nadir, cam_height):
    """A model's outline on the table as the camera sees it: its corners at xy, turned by yaw [rad], each cast
    along its ray onto the table; their convex hull (N x 2, float32, in MILLIMETRES: OpenCV's polygon overlap
    is not exact on outlines a few hundredths across)."""
    c, s_ = math.cos(yaw), math.sin(yaw)
    x = corners[:, 0] * c - corners[:, 1] * s_ + xy[0]
    y = corners[:, 0] * s_ + corners[:, 1] * c + xy[1]
    k = cam_height / (cam_height - corners[:, 2])
    pts = np.column_stack([nadir[0] + (x - nadir[0]) * k, nadir[1] + (y - nadir[1]) * k])
    return cv2.convexHull((pts * MM).astype(np.float32)).reshape(-1, 2)


def overlap(hull, area, other):
    """Intersection over union of two convex outlines (hull with its area, and other), both in mm."""
    inter, _ = cv2.intersectConvexConvex(hull, other)
    union = area + float(cv2.contourArea(other)) - inter
    return float(inter) / union if union > 0 else 0.0


def fit(hull, area, corners, turn, nadir, cam_height):
    """Lay a model where the mask is: (overlap, xy, yaw rad) of the pose whose cast outline covers the mask's
    (hull, on the table) best. Starts: the hull's middle pulled towards the camera by half the model's parallax,
    the hull's rectangle's angle and that + 90 deg (within `turn`); then smaller and smaller steps."""
    (cx, cy), _, angle = cv2.minAreaRect(hull)
    high = float(corners[:, 2].max())
    start = nadir + (np.array([cx, cy]) / MM - nadir) * (cam_height - high / 2) / cam_height
    best = (-1.0, start, 0.0)
    for yaw in {round(math.radians(angle + extra) % math.radians(turn), 4) for extra in (0.0, 90.0, 45.0)}:
        pose = [start[0], start[1], yaw]
        score = overlap(hull, area, cast(corners, pose[:2], pose[2], nadir, cam_height))
        steps = [0.004, 0.004, math.radians(10.0)]
        for _ in range(5):
            moved = True
            while moved:
                moved = False
                for i in range(3):
                    for sign in (1.0, -1.0):
                        trial = list(pose)
                        trial[i] += sign * steps[i]
                        got = overlap(hull, area, cast(corners, trial[:2], trial[2], nadir, cam_height))
                        if got > score + 1e-5:
                            pose, score, moved = trial, got, True
                            break
            steps = [v / 2 for v in steps]
        if score > best[0]:
            best = (score, np.array(pose[:2]), pose[2])
    return best


def top_height(cloud, polygon, camera_to_table, settings=None):
    """How high the object's top is over the table [m], from the depth points inside its mask (the outer pixels
    left out: they mix the object and the table): the `top_quantile` of their heights; None with fewer than
    min_points points."""
    s = {**DEFAULTS, **(settings or {})}
    poly = np.rint(np.asarray(polygon, np.float32).reshape(-1, 2)).astype(np.int32)
    x0, y0 = np.maximum(poly.min(axis=0) - 2, 0)
    x1, y1 = np.minimum(poly.max(axis=0) + 3, [cloud.shape[1], cloud.shape[0]])
    if x1 - x0 < 5 or y1 - y0 < 5:
        return None
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [poly - [x0, y0]], 1)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=2)
    ys, xs = np.nonzero(mask)
    xyz = np.asarray(cloud[y0:y1, x0:x1, :3])[ys, xs].astype(np.float64)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if len(xyz) < s["min_points"]:
        return None
    z = xyz @ camera_to_table[2, :3] + camera_to_table[2, 3]
    z = z[(z > 0.008) & (z < 0.12)]                        # on the object: not the table, not a hand over it
    if len(z) < s["min_points"]:
        return None
    return float(np.quantile(z, s["top_quantile"]))


def check(name, polygon, cam, height=None, settings=None):
    """Is this detection (YOLO's class `name`: cube, cylinder or hexagonal) really a cylinder or a pentagonal prism
    LYING on its side? polygon: its mask outline (pixels); cam: perception/silhouette.py Camera in the TABLE frame;
    height: its top over the table (top_height) or None (the outline alone decides).
    None: it is what YOLO says, standing (that covers its mask best, or nothing covers it well). Else {"name":
    cylinder / hexagonal, "size", "xy" (its middle, TABLE), "top" (its height lying), "yaw" (its long axis' angle,
    deg 0-180), "extent" (across, along that axis [m]), "overlap" / "standing_overlap" (how well it and the best
    standing one cover the mask, 0-1), "other" (the best lying object of the OTHER shape and its overlap)}.
    WHICH lying object: the one whose own outline covers the mask best. That holds the rule "a lying cylinder is
    longer than a lying prism" (66.7 x 40 against 53 x 47 mm; 50 x 30 against 40 x 35): a model 13 mm too long or
    too short leaves that much of the mask uncovered. (Measuring a length and a width off the mask and comparing
    them was tried: the prism's sloping sides and the parallax make that measure wrong half the time.)"""
    from perception.live import resample_outline

    s = {**DEFAULTS, **(settings or {})}
    name = "hexagonal" if name in ("hexagonal_prism", "pentagonal", "pentagonal_prism") else name
    outline = np.array([cam.ray_to_plane(u, v, 0.0)[:2] for u, v in resample_outline(polygon, 2.0)], np.float32)
    hull = cv2.convexHull(outline * np.float32(MM)).reshape(-1, 2)          # in mm (cast)
    area = float(cv2.contourArea(hull))
    if len(hull) < 3 or area <= 0:
        return None
    nadir, cam_height = np.asarray(cam.pos[:2], float), float(cam.pos[2])
    (cx, cy), _, _ = cv2.minAreaRect(hull)
    fits = []
    for model, size, lying, corners, high, turn in models():
        if cam_height <= high or (not lying and model != name):
            continue                                  # standing: only what YOLO says it is
        # an outline much bigger or smaller than the mask's cannot cover it well (the overlap is at most the two
        # areas' ratio): not fitted (most models end here, the check takes a few ms)
        start = nadir + (np.array([cx, cy]) / MM - nadir) * (cam_height - high / 2) / cam_height
        there = float(cv2.contourArea(cast(corners, start, 0.0, nadir, cam_height)))
        ratio = min(area, there) / max(area, there)
        if ratio < QUICK:
            covers, xy, yaw = ratio, start, 0.0
        else:
            covers, xy, yaw = fit(hull, area, corners, turn, nadir, cam_height)
        score = covers
        if height is not None:                        # a height clearly not this model's counts against it
            score -= s["height_weight"] * max(0.0, abs(height - high) - s["height_slack"])
        fits.append((score, model, size, lying, xy, yaw, corners, high, covers))
    standing, others = [f for f in fits if not f[3]], [f for f in fits if f[3]]
    if not standing or not others:
        return None
    up, best = max(standing, key=lambda f: f[0]), max(others, key=lambda f: f[0])
    # YOLO's own class for a cylinder / prism is only overruled by a clearer win than a "cube" (margin_named)
    margin = s["margin"] if name == "cube" else s["margin_named"]
    if best[0] < s["min_overlap"] or best[0] < up[0] + margin:
        return None
    chosen = best
    rival = max((f for f in others if f[1] != best[1]), key=lambda f: f[0], default=None)
    corners = chosen[6]
    return {"name": chosen[1], "size": chosen[2], "xy": chosen[4], "top": chosen[7],
            "yaw": float(math.degrees(chosen[5])) % 180.0,
            "extent": (float(np.ptp(corners[:, 1])), float(np.ptp(corners[:, 0]))),
            "overlap": chosen[8], "standing_overlap": up[8],
            "other": None if rival is None else (rival[1], rival[2], rival[8])}


def check_cube(polygon, cam, height=None, settings=None):
    """check() for a detection YOLO calls a cube."""
    return check("cube", polygon, cam, height, settings)
