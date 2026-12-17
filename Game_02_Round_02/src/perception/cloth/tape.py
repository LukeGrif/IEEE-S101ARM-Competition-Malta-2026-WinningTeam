"""The black tape rectangle on the table, and the top view in millimetres it gives.

    corners = find_tape(image)                    # its centre line's four corners [px], or None
    view = TopView(corners, settings)             # image <-> top view [mm] <-> TABLE frame [m]
    top = view.warp(image)                        # the table seen from straight above, view.px_per_mm px per mm

The tape is found as a thin dark stripe: a black-hat filter (dark against what is around it, whatever the table's
colour and the lighting across it; a shaded table corner is not a stripe), then straight line segments, grouped into
the four sides. Each side is the longest group in its part of the picture (the top, bottom, left or right 42 %),
refitted to the whole stripe along it: its centre line. A cloth lying over part of the tape, the arms crossing it,
marks on the table do not move it. The corners are where the sides meet.

The four corners alone fix a homography between the picture and the table's plane (the tape's centre-line
rectangle, tape.size minus the tape's width, is known), so the top view is in millimetres in every picture without
any other calibration. Its frame ("mm"): origin at the tape centre line's corner nearest the image's top left, X
along the long side (image right), Y along the short side (image down). TABLE (config/arms.yaml: x forward, away
from the arms, y towards follower_pink) is X -> y, Y -> x for the camera as it is mounted (the arms at the top of
the picture), shifted by the tape's centre in the TABLE frame (settings.tape_centre_table).

Only points on the table's plane are mapped exactly: a lifted part of a cloth is seen where its ray meets the
table (perception/cloth/depth.py corrects that with the ZED's depth).
"""
from __future__ import annotations

import cv2
import numpy as np

SIDE_ZONE = 0.42          # a side is looked for in this share of the picture next to its edge
MIN_SIDE = 0.25           # ... and its segments must add up to this share of the picture's width / height


def tape_mask(image):
    """The thin dark stripes of the picture (uint8 0 / 255) and the filter size [px] used."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1]
    k = int(max(15, w / 25)) | 1                          # wider than the tape, much narrower than the table
    hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    t, _ = cv2.threshold(hat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return ((hat > max(t, 25)) & (sat < 100)).astype(np.uint8) * 255, k


def _intersect(l1, l2):
    p, d = l1
    q, e = l2
    t = np.linalg.solve(np.array([d, -e]).T, q - p)
    return p + t[0] * d


def find_tape(image):
    """The tape's centre-line corners in the picture, [top-left, top-right, bottom-right, bottom-left] (4 x 2, px),
    or None when its four sides are not all found."""
    h, w = image.shape[:2]
    mask, k = tape_mask(image)
    segs = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=int(0.05 * w), minLineLength=int(0.12 * w),
                           maxLineGap=int(0.03 * w))
    segs = [] if segs is None else np.asarray(segs).reshape(-1, 4).astype(float)
    groups = {"h": [], "v": []}
    for x1, y1, x2, y2 in segs:
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180.0
        length = np.hypot(x2 - x1, y2 - y1)
        if angle < 20 or angle > 160:
            groups["h"].append(((y1 + y2) / 2, length, (x1, y1, x2, y2)))
        elif 70 < angle < 110:
            groups["v"].append(((x1 + x2) / 2, length, (x1, y1, x2, y2)))
    sides = {}
    for key, (first, last), span, extent in (("h", ("top", "bottom"), h, w), ("v", ("left", "right"), w, h)):
        clusters = []
        for pos, length, seg in sorted(groups[key]):
            if clusters and abs(pos - clusters[-1]["pos"]) < k:
                c = clusters[-1]
                c["segs"].append(seg)
                c["len"] += length
                c["pos"] = (c["pos"] + pos) / 2
            else:
                clusters.append({"pos": pos, "len": length, "segs": [seg]})
        near = [c for c in clusters if c["pos"] < SIDE_ZONE * span and c["len"] > MIN_SIDE * extent]
        far = [c for c in clusters if c["pos"] > (1 - SIDE_ZONE) * span and c["len"] > MIN_SIDE * extent]
        if not near or not far:
            return None
        sides[first] = max(near, key=lambda c: c["len"])
        sides[last] = max(far, key=lambda c: c["len"])
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    lines = {}
    for name, cluster in sides.items():
        picked = []
        for x1, y1, x2, y2 in cluster["segs"]:
            a, b = np.array([x1, y1]), np.array([x2, y2])
            d = (b - a) / np.linalg.norm(b - a)
            n = np.array([-d[1], d[0]])
            along = (pts - a) @ d
            picked.append(pts[(np.abs((pts - a) @ n) < 0.8 * k) & (along > -2) & (along < np.linalg.norm(b - a) + 2)])
        vx, vy, x0, y0 = cv2.fitLine(np.vstack(picked), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        for _ in range(2):                                # the whole stripe along it: the tape's centre line
            p0, d = np.array([x0, y0]), np.array([vx, vy])
            band = pts[np.abs((pts - p0) @ np.array([-d[1], d[0]])) < 0.6 * k]
            vx, vy, x0, y0 = cv2.fitLine(band, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines[name] = (np.array([x0, y0]), np.array([vx, vy]))
    corners = np.array([_intersect(lines["top"], lines["left"]), _intersect(lines["top"], lines["right"]),
                        _intersect(lines["bottom"], lines["right"]), _intersect(lines["bottom"], lines["left"])])
    if not plausible(corners, w, h):
        return None
    return corners


def plausible(corners, w, h, aspect=(0.800 - 0.018) / (0.500 - 0.018), tolerance=0.25):
    """A quadrilateral the tape could be: convex, inside the picture (give or take 10 %), its sides' ratio within
    tolerance of the tape's (a camera looking about straight down)."""
    c = np.asarray(corners, float)
    if not cv2.isContourConvex(c.astype(np.float32).reshape(-1, 1, 2)):
        return False
    if (c[:, 0] < -0.1 * w).any() or (c[:, 0] > 1.1 * w).any() or (c[:, 1] < -0.1 * h).any() or (c[:, 1] > 1.1 * h).any():
        return False
    long = (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2
    short = (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2
    return abs(long / max(short, 1e-6) / aspect - 1.0) < tolerance


class TopView:
    """The picture <-> top view [mm] <-> TABLE frame [m] mappings from the tape's corners."""

    def __init__(self, corners, s, image_shape=None):
        self.corners = np.asarray(corners, np.float32)
        self.ppm = float(s["view"]["px_per_mm"])
        self.margin = 1000.0 * float(s["view"]["margin"])
        width = 1000.0 * float(s["tape"]["width"])
        self.size = (1000.0 * float(s["tape"]["size"][0]) - width, 1000.0 * float(s["tape"]["size"][1]) - width)
        from perception.cloth.settings import tape_centre_table

        self.centre_table = tape_centre_table(s)
        X, Y = self.size
        dst = self.to_px(np.array([[0, 0], [X, 0], [X, Y], [0, Y]], float)).astype(np.float32)
        self.H = cv2.getPerspectiveTransform(self.corners, dst)
        self.Hinv = np.linalg.inv(self.H)
        self.shape = (int(round((Y + 2 * self.margin) * self.ppm)), int(round((X + 2 * self.margin) * self.ppm)))
        self.image_shape = image_shape

    # top-view pixels <-> mm
    def to_px(self, mm):
        return (np.asarray(mm, float) + self.margin) * self.ppm

    def to_mm(self, px):
        return np.asarray(px, float) / self.ppm - self.margin

    def warp(self, image, interpolation=cv2.INTER_LINEAR, border=0):
        return cv2.warpPerspective(image, self.H, (self.shape[1], self.shape[0]), flags=interpolation,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=border)

    def valid(self):
        """The top view's pixels that the picture covers."""
        h, w = self.image_shape[:2]
        return self.warp(np.full((h, w), 255, np.uint8), cv2.INTER_NEAREST) > 0

    def image_to_mm(self, uv):
        pts = cv2.perspectiveTransform(np.asarray(uv, np.float32).reshape(-1, 1, 2), self.H).reshape(-1, 2)
        return self.to_mm(pts)

    def mm_to_image(self, mm):
        pts = self.to_px(np.asarray(mm, float).reshape(-1, 2)).astype(np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Hinv).reshape(-1, 2)

    def mm_to_table(self, mm):
        """Top-view mm -> TABLE frame [m] (x forward, y towards follower_pink)."""
        mm = np.asarray(mm, float).reshape(-1, 2)
        X, Y = self.size
        x = self.centre_table[0] + (mm[:, 1] - Y / 2) / 1000.0
        y = self.centre_table[1] + (mm[:, 0] - X / 2) / 1000.0
        return np.column_stack([x, y])

    def inside(self, mm, grow=0.0):
        """Which points lie within the tape's centre line rectangle grown by `grow` [mm]."""
        mm = np.asarray(mm, float).reshape(-1, 2)
        X, Y = self.size
        return (mm[:, 0] >= -grow) & (mm[:, 0] <= X + grow) & (mm[:, 1] >= -grow) & (mm[:, 1] <= Y + grow)


def calibrated_corners(s, intrinsics):
    """The tape's centre-line corners in the picture [top-left, top-right, bottom-right, bottom-left] (4 x 2 px) from
    the camera calibration (config/calibration/camera.yaml camera_to_table, its tape) and the camera's intrinsics,
    not from finding the tape in the picture: the cloth then shares the arms' frame exactly (the arms' outlines,
    perception/arm_model.py, use the same calibration), and a cloth or an arm over the tape cannot move it.
    None without a camera calibration."""
    from calibration.camera import camera_to_table
    from perception.cloth.settings import tape_centre_table

    T = camera_to_table()
    if T is None or intrinsics is None:
        return None
    cx, cy = tape_centre_table(s)
    width = float(s["tape"]["width"])
    half_y = (float(s["tape"]["size"][0]) - width) / 2          # the long side runs along TABLE y (image right)
    half_x = (float(s["tape"]["size"][1]) - width) / 2          # the short side along TABLE x (image down)
    table = np.array([[cx - half_x, cy - half_y, 0.0], [cx - half_x, cy + half_y, 0.0],
                      [cx + half_x, cy + half_y, 0.0], [cx + half_x, cy - half_y, 0.0]])
    cam = (table - T[:3, 3]) @ T[:3, :3]                        # TABLE -> camera (T is camera -> TABLE)
    fx, fy, ppx, ppy = intrinsics
    return np.column_stack([fx * cam[:, 0] / cam[:, 2] + ppx, fy * cam[:, 1] / cam[:, 2] + ppy])


def calibrated_view(s, intrinsics, image_shape=(720, 1280)):
    """A TopView from the camera calibration (calibrated_corners), or None."""
    corners = calibrated_corners(s, intrinsics)
    return None if corners is None else TopView(corners, s, image_shape)
