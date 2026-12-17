"""Drawing what perception/cloth/detect.py found: on the camera picture and on the top view.

    canvas = draw_image(image, result)       # the picture: the tape, each cloth's outline, corners, state
    top = draw_top(result)                   # the top view in mm: the same, with a 100 mm grid
"""
from __future__ import annotations

import cv2
import numpy as np

STATE_BGR = {"flat": (60, 180, 60), "half": (0, 170, 255), "quarter": (255, 120, 0), "unknown": (60, 60, 230)}


def _text(img, s, org, colour=(255, 255, 255), scale=0.5):
    org = (int(org[0]), int(org[1]))
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def _corners(img, pts, statuses, colour, heights=None):
    for i, (p, status) in enumerate(zip(pts, statuses)):
        centre = tuple(int(round(v)) for v in p)
        if status == "seen":
            cv2.circle(img, centre, 7, colour, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, centre, 8, colour, 2, cv2.LINE_AA)               # inferred: a ring
        label = str(i) + ("" if heights is None or heights[i] is None else f" {heights[i]:.0f}mm")
        _text(img, label, (centre[0] + 8, centre[1] - 6), (255, 255, 255), 0.45)


def draw_image(image, result):
    out = image.copy()
    view = result.view
    if view is None:
        _text(out, "tape not found", (15, 30), (60, 60, 255), 0.8)
        return out
    cv2.polylines(out, [np.rint(view.corners).astype(np.int32)], True, (255, 255, 255) if result.tape_found
                  else (60, 60, 255), 1, cv2.LINE_AA)
    for c in result.cloths:
        colour = STATE_BGR.get(c.state, (255, 255, 255))
        if c.outline_mm is not None:
            cv2.polylines(out, [np.rint(view.mm_to_image(c.outline_mm)).astype(np.int32)], True, colour, 1,
                          cv2.LINE_AA)
        px = view.mm_to_image(c.corners_mm)
        cv2.polylines(out, [np.rint(px).astype(np.int32)], True, colour, 2, cv2.LINE_AA)
        _corners(out, px, c.corner_status, colour, c.corner_height_mm)
        centre = view.mm_to_image(c.centre_mm[None])[0]
        _text(out, f"#{c.id} {c.colour} {c.state} {c.size_mm[0]:.0f}x{c.size_mm[1]:.0f}"
              + (" LIFTED" if c.lifted else ""), (centre[0] - 70, centre[1]), colour)
    _text(out, f"{len(result.cloths)} cloth(s) | table a*b* {result.table_ab[0]:.0f},{result.table_ab[1]:.0f} "
               f"| threshold {result.threshold:.0f}" + ("" if result.tape_found else " | TAPE NOT FOUND: last view"),
          (15, 25), (255, 255, 255), 0.55)
    return out


def draw_top(result):
    if result.view is None or result.top is None:
        return np.zeros((300, 400, 3), np.uint8)
    view = result.view
    out = result.top.copy()
    X, Y = view.size
    for x in np.arange(0, X + 1, 100):
        cv2.line(out, tuple(np.rint(view.to_px([x, -20])).astype(int)), tuple(np.rint(view.to_px([x, Y + 20])).astype(int)),
                 (200, 200, 200), 1)
    for y in np.arange(0, Y + 1, 100):
        cv2.line(out, tuple(np.rint(view.to_px([-20, y])).astype(int)), tuple(np.rint(view.to_px([X + 20, y])).astype(int)),
                 (200, 200, 200), 1)
    if result.cloth_mask is not None:
        tint = out.copy()
        tint[result.cloth_mask] = (255, 255, 255)
        out = cv2.addWeighted(tint, 0.25, out, 0.75, 0)
    for c in result.cloths:
        colour = STATE_BGR.get(c.state, (255, 255, 255))
        px = view.to_px(c.corners_mm)
        cv2.polylines(out, [np.rint(px).astype(np.int32)], True, colour, 2, cv2.LINE_AA)
        _corners(out, px, c.corner_status, colour, c.corner_height_mm)
        centre = view.to_px(c.centre_mm)
        _text(out, f"#{c.id} {c.state} {c.size_mm[0]:.0f}x{c.size_mm[1]:.0f} mm", (centre[0] - 60, centre[1]), colour)
    _text(out, "top view, 100 mm grid", (10, 20), (255, 255, 255), 0.5)
    return out
