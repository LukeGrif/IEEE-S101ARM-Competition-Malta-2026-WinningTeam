"""The ZED's depth for the cloths: which parts are lifted, and which corners are still on the table.

    hm = HeightMap.from_cloud(cloud_xyz, view)        # cloud: H x W x 3 (or 4) [m], the left image's pixels
    result = detect(image, settings, depth=hm)         # perception.py calls annotate()

The table's plane is fitted to the depth points inside the tape (RANSAC: most of them are table; a flat cloth is a
few mm thick), so no camera calibration is needed for heights either. Every pixel's height over that plane is then
warped into the top view. A point above the table is not where the top view shows it (the top view maps rays onto the
table): its real position is its foot on the plane, mapped into the top view's mm by a similarity fitted between the
plane's coordinates and the top view on the table's own points (to_mm).

annotate(): per cloth, each corner's height (the median of the cloth's heights around it), lifted when cloth is
higher than depth.lifted_above, and for a lifted cloth the part still on the table (lower than depth.on_table):
its outline, and the corners that are true cloth corners on the ground: right-angled vertices of that outline whose
two edges both border the table (not the line where the cloth leaves the table, which borders lifted cloth). The
highest point (where an arm holds it, usually) is reported at its real position. No cloth physics: a held corner's
position comes from the arm (forward kinematics) and the rest from what the camera sees.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class HeightMap:
    height_top: np.ndarray        # top view, height over the table [mm], NaN where unknown
    points: np.ndarray            # H x W x 3, the cloud (camera frame) [m]
    normal: np.ndarray            # the table plane: unit normal (towards the camera) and offset: n.p + d = 0
    offset: float
    basis: np.ndarray             # 2 x 3, the plane's in-plane axes
    origin: np.ndarray            # a point on the plane
    to_mm: np.ndarray             # 2 x 3 affine: plane coordinates [m] -> top-view mm

    def foot_mm(self, xyz):
        """Points (n x 3, camera frame) -> their feet on the table in top-view mm (n x 2), and heights [mm]."""
        xyz = np.asarray(xyz, float).reshape(-1, 3)
        h = xyz @ self.normal + self.offset
        foot = xyz - np.outer(h, self.normal)
        uv = (foot - self.origin) @ self.basis.T
        return np.column_stack([uv, np.ones(len(uv))]) @ self.to_mm.T, 1000.0 * h

    @classmethod
    def from_cloud(cls, cloud, view, iterations=200, tolerance=0.004, seed=0):
        pts = np.asarray(cloud, float)[..., :3]
        H, W = pts.shape[:2]
        inside = np.zeros((H, W), np.uint8)
        cv2.fillPoly(inside, [np.rint(view.corners).astype(np.int32)], 1)
        ok = np.isfinite(pts).all(axis=2) & (inside > 0)
        sample = pts[ok]
        if len(sample) < 100:
            raise ValueError("too few depth points inside the tape")
        rng = np.random.default_rng(seed)
        if len(sample) > 20000:
            sample = sample[rng.choice(len(sample), 20000, replace=False)]
        best, best_n = None, -1
        for _ in range(iterations):
            a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
            n = np.cross(b - a, c - a)
            if np.linalg.norm(n) < 1e-9:
                continue
            n /= np.linalg.norm(n)
            count = int((np.abs((sample - a) @ n) < tolerance).sum())
            if count > best_n:
                best, best_n = (n, a), count
        n, a = best
        inliers = sample[np.abs((sample - a) @ n) < tolerance]
        centre = inliers.mean(axis=0)
        _, _, vt = np.linalg.svd(inliers - centre, full_matrices=False)    # (full: an N x N matrix, seconds)
        n = vt[2]
        if n @ (-centre) < 0:                               # towards the camera (the origin of its frame)
            n = -n
        d = -float(n @ centre)
        e1 = vt[0] - (vt[0] @ n) * n
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        basis = np.stack([e1, e2])
        height = (pts @ n + d) * 1000.0
        height[~np.isfinite(pts).all(axis=2)] = np.nan
        # the plane's coordinates -> top-view mm, fitted on table pixels (on the plane: the homography is exact there)
        table = ok & (np.abs(height) < 1000.0 * tolerance)
        ys, xs = np.nonzero(table)
        if len(xs) > 4000:
            pick = rng.choice(len(xs), 4000, replace=False)
            ys, xs = ys[pick], xs[pick]
        mm = view.image_to_mm(np.column_stack([xs, ys]))
        uv = (pts[ys, xs] - centre) @ basis.T
        A = np.column_stack([uv, np.ones(len(uv))])
        to_mm = np.linalg.lstsq(A, mm, rcond=None)[0].T
        height_top = view.warp(np.nan_to_num(height, nan=-9999.0).astype(np.float32), cv2.INTER_NEAREST, -9999.0)
        height_top[height_top < -9000] = np.nan
        return cls(height_top=height_top, points=pts, normal=n, offset=d, basis=basis, origin=centre, to_mm=to_mm)


def annotate(cloths, hm, view, s):
    lifted_above = 1000.0 * float(s["depth"]["lifted_above"])
    on_table = 1000.0 * float(s["depth"]["on_table"])
    window = max(3, int(round(10 * view.ppm)))
    for c in cloths:
        heights = []
        for corner in c.corners_mm:
            x, y = np.rint(view.to_px(corner)).astype(int)
            y0, y1, x0, x1 = max(y - window, 0), y + window + 1, max(x - window, 0), x + window + 1
            patch = hm.height_top[y0:y1, x0:x1][c.mask[y0:y1, x0:x1]]
            patch = patch[np.isfinite(patch)]
            heights.append(float(np.median(patch)) if len(patch) else None)
        c.corner_height_mm = heights
        c.corner_status = ["lifted" if hh is not None and hh > lifted_above else st
                           for hh, st in zip(heights, c.corner_status)]
        h = hm.height_top[c.mask]
        high = np.isfinite(h) & (h > lifted_above)
        c.lifted = bool(high.sum() > 0.02 * c.mask.sum())
        if not c.lifted:
            continue
        ground = c.mask & np.isfinite(hm.height_top) & (hm.height_top < on_table)
        c.notes.append(f"lifted: {100 * high.sum() / max(c.mask.sum(), 1):.0f} % of it is above "
                       f"{lifted_above:.0f} mm")
        corners = ground_corners(ground, c.mask & ~ground, view)
        c.ground_corners_mm = corners
        if corners:
            c.notes.append(f"{len(corners)} corner(s) on the table: "
                           + ", ".join(f"({x:.0f}, {y:.0f})" for x, y in corners))
        c.lifted_corners = lifted_corners(c.mask & np.isfinite(hm.height_top) & (hm.height_top > lifted_above),
                                          ground, hm, view)
        if c.lifted_corners:
            c.notes.append("lifted corner(s) at " + ", ".join(f"({x:.0f}, {y:.0f}) {h:.0f} mm up"
                                                              for x, y, h in c.lifted_corners))
        top = np.nanargmax(np.where(c.mask, hm.height_top, -np.inf))
        ty, tx = np.unravel_index(top, c.mask.shape)
        # its real place: the 3D point seen at that top-view pixel, back in the picture
        u, v = view.mm_to_image(view.to_mm(np.array([[tx, ty]], float)))[0]
        u, v = int(round(u)), int(round(v))
        if 0 <= v < hm.points.shape[0] and 0 <= u < hm.points.shape[1] and np.isfinite(hm.points[v, u]).all():
            mm, hz = hm.foot_mm(hm.points[v, u])
            c.highest_mm = (float(mm[0, 0]), float(mm[0, 1]), float(hz[0]))
            c.notes.append(f"highest point {hz[0]:.0f} mm up over ({mm[0, 0]:.0f}, {mm[0, 1]:.0f})")


def lifted_corners(lifted, ground, hm, view, spacing=80.0):
    """Where the lifted part's corners really are: the cloud's points seen at its top-view pixels, as (x, y) over the
    table [mm] and height [mm]; the (up to two, spacing mm apart) farthest from the part still on the table. With
    nothing on the table: the two highest. [(x, y, h)]."""
    ys, xs = np.nonzero(lifted)
    if len(xs) < 30:
        return []
    if len(xs) > 3000:
        pick = np.random.default_rng(0).choice(len(xs), 3000, replace=False)
        ys, xs = ys[pick], xs[pick]
    uv = np.rint(view.mm_to_image(view.to_mm(np.column_stack([xs, ys]).astype(float)))).astype(int)
    H, W = hm.points.shape[:2]
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    pts = hm.points[uv[ok, 1], uv[ok, 0]]
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 30:
        return []
    mm, h = hm.foot_mm(pts)
    # the corners of the lifted part's outline over the table (its feet's convex hull, simplified)
    hull = cv2.convexHull(mm.astype(np.float32))
    verts = cv2.approxPolyDP(hull, 0.04 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(float)
    nearest = [int(np.argmin(np.linalg.norm(mm - v, axis=1))) for v in verts]
    if ground.sum() > 50:
        gy, gx = np.nonzero(ground)
        g = view.to_mm(np.column_stack([gx, gy]).astype(float))
        g = g[np.random.default_rng(1).choice(len(g), min(len(g), 400), replace=False)]
        score = np.min(np.linalg.norm(verts[:, None, :] - g[None, :, :], axis=2), axis=1)
    else:
        score = h[nearest]
    out = []
    for i in np.argsort(-score):
        if all(np.linalg.norm(verts[i] - np.array(p[:2])) > spacing for p in out):
            out.append((float(verts[i, 0]), float(verts[i, 1]), float(h[nearest[i]])))
        if len(out) == 2:
            break
    return out


def ground_corners(ground, lifted, view, min_edge=40.0, angle_tol=25.0):
    """The true cloth corners of the part still on the table: right-angled vertices of its outline whose two edges
    both border the table (not lifted cloth). [(x, y) mm]."""
    if ground.sum() < 50:
        return []
    contours, _ = cv2.findContours(ground.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    poly = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True).reshape(-1, 2).astype(float)
    near_lifted = cv2.dilate(lifted.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    n = len(poly)
    good_edge = []
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        samples = [p + t * (q - p) for t in np.linspace(0.2, 0.8, 7)]
        borders_lifted = sum(near_lifted[int(round(y)), int(round(x))] for x, y in samples
                             if 0 <= int(round(y)) < ground.shape[0] and 0 <= int(round(x)) < ground.shape[1])
        long_enough = np.linalg.norm(q - p) / view.ppm >= min_edge
        good_edge.append(long_enough and borders_lifted <= 2)
    out = []
    for i in range(n):
        prev_edge, next_edge = good_edge[i - 1], good_edge[i]
        if not (prev_edge and next_edge):
            continue
        a, b = poly[i - 1] - poly[i], poly[(i + 1) % n] - poly[i]
        angle = math.degrees(math.acos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))
        if abs(angle - 90.0) <= angle_tol:
            out.append(tuple(view.to_mm(poly[i])))
    return out
