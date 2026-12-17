"""A sweep through a pile nothing can be picked from (numpy only: no PyBullet).

    lines = sweep_lines(stuck, objects, bins, base, other_base, settings)     # [(start xy, end xy)], best first

When an arm's plans fail again and again (config/games/pick_and_place_simple.yaml sweep.after_failures), the objects
stand too close together for two fingers anywhere. The arm then pushes the closed gripper through the pile along one
short straight line, low over the table (planning/pick_planner.py plan_sweep), goes home and looks again: the
objects pushed apart have room round them. Everything here is in the TABLE frame.

The line goes through the middle of the most crowded of the objects that had no plan (it and what stands within
`cluster` of it). It starts just outside the pile, where the gripper can come down on the bare table, and ends
`length` farther. Of the directions round the pile, those are kept whose line stays inside what the arm reaches, on
the arm's own side, off the bins and inside the taped area (so nothing is pushed off it); the best ends where there
is the most bare table (the pushed objects have somewhere to go).
"""
from __future__ import annotations

import math

import numpy as np

DEFAULTS = {"length": 0.14, "cluster": 0.08, "clear_start": 0.045, "bin_clearance": 0.11, "edge": 0.07,
            "reach_inside": 0.04, "min_reach": 0.14, "other_arm": 0.22, "directions": 12}


def _segment_distance(a, b, p):
    """Distance from point(s) p (N x 2) to the segment a-b."""
    a, b, p = np.asarray(a, float), np.asarray(b, float), np.atleast_2d(np.asarray(p, float))
    ab = b - a
    t = np.clip((p - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def taped_area(tape):
    """camera.yaml's tape as (x0, x1, half width across y) of the taped area [m], or None (not measured)."""
    try:
        across, forward = (float(v) for v in tape["size"])
        near = float(tape["near"])
    except (KeyError, TypeError, ValueError):
        return None
    return near, near + forward, across / 2.0


def sweep_lines(stuck, objects, bins, base, other_base=None, max_reach=0.45, own_side=None, tape=None,
                settings=None, *, allow_single=False):
    """The lines to sweep along, best first: [(start xy, end xy)] (TABLE frame, [] when there is none).
    stuck: the objects (marks or detections, "xyz") that had no plan; objects: every object on the table; bins:
    the bins ("xyz"); base / other_base: this arm's and the other arm's base xy; max_reach [m]; own_side(xy) ->
    bool: the point is where this arm may work now (None: anywhere); tape: camera.yaml's tape (None: no edge
    kept); settings: config/games/pick_and_place_simple.yaml sweep (DEFAULTS)."""
    s = {**DEFAULTS, **{k: v for k, v in (settings or {}).items() if k in DEFAULTS and v is not None}}
    xy = np.array([np.asarray(o["xyz"], float)[:2] for o in objects], float).reshape(-1, 2)
    stuck_xy = np.array([np.asarray(o["xyz"], float)[:2] for o in stuck], float).reshape(-1, 2)
    min_cluster = 1 if allow_single else 2
    if not len(stuck_xy) or len(xy) < min_cluster:
        return []
    # the most crowded of the stuck objects, and the middle of what stands round it
    near = [(np.linalg.norm(xy - p, axis=1) <= s["cluster"]) for p in stuck_xy]
    crowd = max(range(len(stuck_xy)), key=lambda i: int(near[i].sum()))
    if int(near[crowd].sum()) < min_cluster:
        return []                                    # it stands alone: a sweep would not make room
    pile = xy[near[crowd]]
    centre = pile.mean(axis=0)
    rest = xy[~near[crowd]]
    base = np.asarray(base, float)[:2]
    bin_xy = np.array([np.asarray(b["xyz"], float)[:2] for b in bins], float).reshape(-1, 2)
    area = taped_area(tape) if tape else None
    out = []
    for k in range(int(s["directions"])):
        a = 2 * math.pi * k / int(s["directions"])
        d = np.array([math.cos(a), math.sin(a)])
        # the start: back from the pile's middle until the gripper comes down on the bare table
        back = float(max((pile - centre) @ -d)) + s["clear_start"]
        start = centre - d * back
        end = start + d * s["length"]
        if np.linalg.norm(xy - start, axis=1).min() < s["clear_start"] - 1e-9:
            continue                                 # an object where the gripper would come down
        reach = [float(np.linalg.norm(p - base)) for p in (start, end)]
        if max(reach) > max_reach - s["reach_inside"] or min(reach) < s["min_reach"] \
                or float(_segment_distance(start, end, base)[0]) < s["min_reach"]:
            continue
        if len(bin_xy) and float(_segment_distance(start, end, bin_xy).min()) < s["bin_clearance"]:
            continue
        if other_base is not None and float(_segment_distance(start, end, np.asarray(other_base, float)[:2])[0]) \
                < s["other_arm"]:
            continue
        if own_side is not None and not all(own_side(start + d * t) for t in np.linspace(0.0, s["length"], 8)):
            continue
        if area is not None and not (area[0] + s["edge"] <= end[0] <= area[1] - s["edge"]
                                     and abs(end[1]) <= area[2] - s["edge"]):
            continue                                 # the pushed objects would go to the tape's edge
        room = [float(np.linalg.norm(rest - end, axis=1).min())] if len(rest) else [1.0]
        if len(bin_xy):
            room.append(float(np.linalg.norm(bin_xy - end, axis=1).min()))
        out.append((min(room), start, end))
    out.sort(key=lambda item: -item[0])
    return [(start, end) for _, start, end in out]
