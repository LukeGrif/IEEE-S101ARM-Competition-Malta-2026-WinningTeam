"""Render-and-compare: fit the STL to the YOLO mask by simulating the camera.

For a candidate (size x resting pose) placed on the table at (X, Y, yaw), the whole STL is
projected through the calibrated camera. That gives the outline the camera *would* see (top
face plus the visible sides, at the right angle), which is compared with the YOLO mask by
IoU. X, Y, yaw (and size / pose) are searched for the best IoU. The top-face centre then
comes from the STL, straight above the object's centre.

Depth on the object is NOT used (it is unreliable on dark objects). The point cloud is only
used for the local table height around each object (the table depth is good), and to
estimate the camera lens parameters.

Usage:
    python -m perception.silhouette                 # newest case
    python -m perception.silhouette <case_dir>

Writes into the case folder:
    silhouette_centres.png   camera image with only the top-face centres (+ close-ups);
                             red = this method, cyan = depth top-face method (top_face.py)
    silhouette_fit.png       close-ups with the predicted outline (green) vs YOLO mask (white)
    silhouette.json          centres and fit scores
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from perception.matching import rot_z

SS = 2  # supersampling of the comparison raster


class Camera:
    def __init__(self, T_cam_to_table, K):
        Ti = np.linalg.inv(T_cam_to_table)
        self.R, self.t = Ti[:3, :3], Ti[:3, 3]
        self.K = K
        self.pos = T_cam_to_table[:3, 3]

    def project(self, table_xyz):
        p = np.asarray(table_xyz).reshape(-1, 3) @ self.R.T + self.t
        fx, fy, cx, cy = self.K
        return np.column_stack((fx * p[:, 0] / p[:, 2] + cx, fy * p[:, 1] / p[:, 2] + cy))

    def ray_to_plane(self, u, v, z):
        """Table point where the ray through pixel (u, v) meets the plane Z = z."""
        fx, fy, cx, cy = self.K
        d_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        d = self.R.T @ d_cam
        s = (z - self.pos[2]) / d[2]
        return self.pos + s * d


@dataclass
class SilhouetteFit:
    candidate: object
    iou: float
    x: float
    y: float
    yaw: float
    table_z: float

    def pose_points(self, local):
        return local @ rot_z(self.yaw).T + np.array([self.x, self.y, self.table_z])

    @property
    def top_center(self):
        return self.pose_points(self.candidate.top_center[None])[0]

    @property
    def center(self):
        return self.pose_points(self.candidate.com[None])[0]


class SilhouetteMatcher:
    def __init__(self, cam, obj, pad=30):
        self.cam = cam
        self.obj = obj
        lo = np.floor(obj.polygon_full.min(axis=0)).astype(int) - pad
        hi = np.ceil(obj.polygon_full.max(axis=0)).astype(int) + pad
        self.origin = lo
        self.shape = tuple(((hi - lo) * SS)[::-1])
        self.target = self._fill([obj.polygon_full])
        self.area_t = float(self.target.sum())

    def _fill(self, polys_px):
        img = np.zeros(self.shape, np.uint8)
        pts = [np.rint((p - self.origin) * SS * 4).astype(np.int32) for p in polys_px]  # 2 bits subpixel
        cv2.fillPoly(img, pts, 1, lineType=cv2.LINE_8, shift=2)
        return img

    def render(self, cand, x, y, yaw, tz):
        """Silhouette of the model as the camera sees it. All official shapes are convex, so
        it is exactly the convex hull of the projected vertices."""
        verts = getattr(cand, "_hull_verts", None)
        if verts is None:
            verts = cand._hull_verts = np.unique(np.round(cand.tris.reshape(-1, 3), 7), axis=0)
        uv = self.cam.project(verts @ rot_z(yaw).T + np.array([x, y, tz]))
        hull = cv2.convexHull(np.rint((uv - self.origin) * SS * 4).astype(np.int32))
        img = np.zeros(self.shape, np.uint8)
        cv2.fillConvexPoly(img, hull, 1, lineType=cv2.LINE_8, shift=2)
        return img

    def iou(self, cand, x, y, yaw, tz):
        m = self.render(cand, x, y, yaw, tz)
        inter = float(cv2.countNonZero(cv2.bitwise_and(m, self.target)))
        return inter / (self.area_t + float(cv2.countNonZero(m)) - inter + 1e-9)

    STEPS = [(0.004, np.radians(6)), (0.002, np.radians(3)), (0.001, np.radians(1.5)),
             (0.0005, np.radians(0.75)), (0.00025, np.radians(0.4))]

    def start_xy(self, cand, tz):
        """Start position: the ray through the mask centre meets the plane at half height."""
        u, v = self.obj.polygon_full.mean(axis=0)
        x0, y0, _ = self.cam.ray_to_plane(u, v, tz + cand.height / 2)
        return x0, y0

    def _search(self, cand, tz, p, steps, trace=None):
        """Pattern search on (x, y, yaw): try +-step moves, keep any that raise IoU, then halve."""
        n = cand.sym_order
        s = self.iou(cand, *p, tz)
        if trace is not None:
            trace.append((*p, s))
        for dxy, dyaw in steps:
            improved = True
            while improved:
                improved = False
                moves = [(dxy, 0, 0), (-dxy, 0, 0), (0, dxy, 0), (0, -dxy, 0)]
                if n != 0:
                    moves += [(0, 0, dyaw), (0, 0, -dyaw)]
                for m in moves:
                    q = p + m
                    sq = self.iou(cand, *q, tz)
                    if sq > s + 1e-6:
                        p, s, improved = q, sq, True
                        if trace is not None:
                            trace.append((*p, s))
        return p, s

    def _make_fit(self, cand, p, s, tz):
        n = cand.sym_order
        period = 2 * np.pi / max(n, 1)
        yaw = 0.0 if n == 0 else (p[2] + period / 2) % period - period / 2
        return SilhouetteFit(cand, s, p[0], p[1], yaw, tz)

    def fit(self, cand, tz, yaw_starts=6, trace=None):
        """Full search for one candidate from several start yaws. If `trace` is a list, the
        accepted steps of the winning start are appended to it as (x, y, yaw, iou)."""
        x0, y0 = self.start_xy(cand, tz)
        n = cand.sym_order
        period = 2 * np.pi / max(n, 1)
        starts = [0.0] if n == 0 else [period * (k / yaw_starts - 0.5) for k in range(yaw_starts)]
        best, best_trace = None, None
        for yaw0 in starts:
            tr = [] if trace is not None else None
            p, s = self._search(cand, tz, np.array([x0, y0, yaw0]), self.STEPS, tr)
            if best is None or s > best.iou:
                best, best_trace = self._make_fit(cand, p, s, tz), tr
        if trace is not None:
            trace.extend(best_trace)
        return best

    def refine(self, prev_fit, tz):
        """Tracking: start from last frame's pose, small steps only (a few ms)."""
        p = np.array([prev_fit.x, prev_fit.y, prev_fit.yaw])
        p, s = self._search(prev_fit.candidate, tz, p, self.STEPS[2:])
        return self._make_fit(prev_fit.candidate, p, s, tz)


# ------------------------------------------------------------------------------- drawing
