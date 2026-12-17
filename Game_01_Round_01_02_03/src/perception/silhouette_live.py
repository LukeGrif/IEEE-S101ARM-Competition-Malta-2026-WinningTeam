"""Real-time render-and-compare: YOLO masks -> STL silhouette fit -> top-face centres.

Each new object gets a full fit (every size x pose, ~0.1-0.2 s). After that it is TRACKED:
every frame only refines last frame's pose with small steps (~2-5 ms per object). A full
re-fit runs again when the overlap (IoU) drops, every --refit-every frames, or on 'r'.

Sources:
    python -m perception.silhouette_live                      # live ZED + YOLO
    python -m perception.silhouette_live --weights runs/segment/train-3/weights/best.pt
    python -m perception.silhouette_live --replay point_cloud_mathing/case_...   # no camera

Keys (click the window first):
    q / ESC quit      r  re-fit all objects      p  pause      c  centres only / full overlay
    s  save the current centres to point_cloud_mathing/live_results/

Display: white = YOLO mask, green = STL outline as the camera should see it, red + = top-face
centre, label = track id, class, size/pose, table X Y Z (mm), IoU.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import os

os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts/truetype/dejavu")  # silences OpenCV Qt font warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from perception import object_models as models
from perception.silhouette import SilhouetteMatcher

SHAPE_CLASSES = set(models.CLASS_TO_STL)


class Detection:
    """What the matcher needs from a YOLO detection."""

    def __init__(self, class_name, confidence, polygon_full):
        self.class_name = class_name
        self.confidence = confidence
        self.polygon_full = np.asarray(polygon_full, np.float64)
        self.centroid = self.polygon_full.mean(axis=0)


def local_table_z(cloud_xyz, T, det, all_mask, ring=(8, 30), default=0.0):
    """Median table height in a ring of pixels just outside the mask (table depth is good)."""
    lo = np.floor(det.polygon_full.min(axis=0)).astype(int) - ring[1] - 2
    hi = np.ceil(det.polygon_full.max(axis=0)).astype(int) + ring[1] + 2
    h, w = cloud_xyz.shape[:2]
    lo, hi = np.maximum(lo, 0), np.minimum(hi, [w, h])
    m = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
    cv2.fillPoly(m, [np.rint(det.polygon_full - lo).astype(np.int32)], 1)
    outer = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=ring[1])
    ring_px = outer & (1 - all_mask[lo[1]:hi[1], lo[0]:hi[0]])
    ys, xs = np.nonzero(ring_px)
    if len(xs) < 20:
        return default
    xyz = np.asarray(cloud_xyz[ys + lo[1], xs + lo[0]], dtype=np.float64)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if len(xyz) < 20:
        return default
    z = (xyz @ T[:3, :3].T + T[:3, 3])[:, 2]
    return float(np.median(z))


def intrinsics_from_cloud(cloud_xyz, step=8):
    """fx, fy, cx, cy by fitting u = fx X/Z + cx, v = fy Y/Z + cy to a camera-frame cloud."""
    h, w = cloud_xyz.shape[:2]
    v, u = np.mgrid[0:h:step, 0:w:step]
    xyz = np.asarray(cloud_xyz[::step, ::step], dtype=np.float64)
    ok = np.isfinite(xyz).all(axis=2) & (xyz[..., 2] > 0.1)
    X, Y, Z = xyz[ok, 0], xyz[ok, 1], xyz[ok, 2]
    fx, cx = np.linalg.lstsq(np.column_stack((X / Z, np.ones_like(Z))), u[ok], rcond=None)[0]
    fy, cy = np.linalg.lstsq(np.column_stack((Y / Z, np.ones_like(Z))), v[ok], rcond=None)[0]
    return fx, fy, cx, cy


class Track:
    _next = 1

    def __init__(self, det):
        self.id = Track._next
        Track._next += 1
        self.class_name = det.class_name
        self.centroid = det.centroid
        self.fit = None
        self.top_center = None      # smoothed, table frame (m)
        self.since_full = 0
        self.missed = 0
        self.matcher = None


class LiveFitter:
    def __init__(self, cam, T, refit_every=60, min_iou=0.85, max_full_per_frame=2, smooth=0.5):
        self.cam, self.T = cam, T
        self.refit_every, self.min_iou = refit_every, min_iou
        self.max_full = max_full_per_frame
        self.smooth = smooth
        self.tracks = []
        self.cands = {}
        for cls in SHAPE_CLASSES:     # load every STL once up front
            shape = models.CLASS_TO_STL[cls]
            if shape not in self.cands:
                self.cands[shape] = models.load_candidates(shape)
        self.force_refit = False

    def candidates(self, class_name):
        return self.cands.get(models.CLASS_TO_STL.get(class_name), [])

    def _associate(self, dets):
        """Greedy nearest-centroid matching of detections to tracks of the same class."""
        pairs, used_t, used_d = [], set(), set()
        cost = []
        for i, d in enumerate(dets):
            for j, t in enumerate(self.tracks):
                if t.class_name == d.class_name:
                    dist = np.linalg.norm(t.centroid - d.centroid)
                    if dist < 40:
                        cost.append((dist, i, j))
        for dist, i, j in sorted(cost):
            if i not in used_d and j not in used_t:
                pairs.append((i, j))
                used_d.add(i)
                used_t.add(j)
        return pairs, used_d, used_t

    def update(self, dets, cloud_xyz):
        dets = [d for d in dets if d.class_name in SHAPE_CLASSES]
        h, w = cloud_xyz.shape[:2]
        all_mask = np.zeros((h, w), np.uint8)
        for d in dets:
            cv2.fillPoly(all_mask, [np.rint(d.polygon_full).astype(np.int32)], 1)
        all_mask = cv2.dilate(all_mask, np.ones((3, 3), np.uint8), iterations=8)

        pairs, _, used_t = self._associate(dets)
        matched = {i: self.tracks[j] for i, j in pairs}
        for j, t in enumerate(self.tracks):
            if j not in used_t:
                t.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= 5]   # forget objects gone >5 frames
        live = []
        for i, d in enumerate(dets):
            t = matched.get(i)
            if t is None:
                t = Track(d)
                self.tracks.append(t)
            live.append((d, t))

        full_budget = self.max_full
        timing = {"refine": 0.0, "full": 0.0}
        for d, t in live:
            t.centroid, t.missed = d.centroid, 0
            cands = self.candidates(d.class_name)
            if not cands:
                continue
            tz = local_table_z(cloud_xyz, self.T, d, all_mask,
                               default=t.fit.table_z if t.fit is not None else 0.0)
            t.matcher = SilhouetteMatcher(self.cam, d)
            need_full = (t.fit is None or self.force_refit or t.since_full >= self.refit_every)
            if t.fit is not None and not need_full:
                t0 = time.perf_counter()
                f = t.matcher.refine(t.fit, tz)
                timing["refine"] += time.perf_counter() - t0
                need_full = f.iou < self.min_iou
                if not need_full:
                    t.fit = f
                    t.since_full += 1
            if need_full and full_budget > 0:
                full_budget -= 1
                t0 = time.perf_counter()
                t.fit = max((t.matcher.fit(c, tz) for c in cands), key=lambda f: f.iou)
                timing["full"] += time.perf_counter() - t0
                t.since_full = 0
            if t.fit is not None:
                tc = t.fit.top_center
                t.top_center = tc if t.top_center is None or need_full else \
                    self.smooth * t.top_center + (1 - self.smooth) * tc
        self.force_refit = False
        return [t for _, t in live], timing


# ------------------------------------------------------------------------------- sources


IN_BIN_OVERLAP = 0.5    # share of an object's mask inside a bin's outline that makes it "in the bin" (left out)


# ------------------------------------------------------------------------------- display
