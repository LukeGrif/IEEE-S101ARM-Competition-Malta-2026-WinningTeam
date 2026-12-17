"""Two-arm task coordination: which arm does what, handoffs through the middle, and who may be where.

The motion layer (IK + RRT-Connect + follow_path) moves one arm from A to B. This layer decides the tasks:

    build_tasks(shapes, boxes, ...)   every shape becomes a DIRECT task (one arm reaches the shape and its box) or a
                                      HANDOFF (the arm nearest the shape puts it on a handoff point in the middle,
                                      then the other arm takes it from there to the box), or is skipped with a reason
    Regions                           the field is split along the line between the two bases into
                                      <arm A's side> | middle | <arm B's side>; a task needs every region it touches
                                      (always its own arm's side, the middle for a handoff point near the centre ...)
    Coordinator                       hands each arm (a worker thread running the arm's state machine) the next
                                      task it may do: its own, ready (a handoff's second half waits for the first),
                                      and whose regions are all free; it reserves them all at once (no deadlock)
                                      and frees them when the arm is back home

With parallel=False only one task runs at a time (the safe default); with parallel=True the arms work at the same
time whenever their tasks touch different regions, e.g. both working on their own sides.
"""
from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass, field

import numpy as np

DIRECT, TO_HANDOFF, FROM_HANDOFF = "direct", "to_handoff", "from_handoff"


@dataclass
class Task:
    id: int
    kind: str                     # DIRECT, TO_HANDOFF or FROM_HANDOFF
    arm: str
    shape: dict                   # the shape's mark: colour, xyz (TABLE frame; its top), state ...
    box: dict                     # the box it ends in (for TO_HANDOFF: where the second half takes it)
    slot: int | None = None       # handoff point index (TO_HANDOFF: where to put it; FROM_HANDOFF: where it is)
    then_arm: str | None = None   # TO_HANDOFF: the arm that does the second half
    depends_on: int | None = None
    state: str = "waiting"        # waiting, running, done, failed, cancelled
    attempts: int = 0
    regions: frozenset = field(default_factory=frozenset)
    note: str = ""
    blocked_at: int | None = None  # no plan with objects close around it: waits until progress passes this
    reassigned: bool = False      # given to the other arm once already
    unseen: int = 0               # attempts that found the object or its bin not in view (not counted as attempts)

    def label(self):
        point = "" if self.slot is None else f" H{self.slot}"
        where = {DIRECT: f"-> {self.box['colour']} box", TO_HANDOFF: f"-> handoff{point}",
                 FROM_HANDOFF: f"handoff{point} -> {self.box['colour']} box"}[self.kind]
        return f"#{self.id} {self.arm}: {self.shape.get('label', self.shape['colour'] + ' shape')} {where}"


class Regions:
    """The field split along the line between the two arms' bases: each arm's side and the middle strip."""

    def __init__(self, bases: dict, middle_half_width: float):
        self.bases = {name: np.asarray(xy, float) for name, xy in bases.items()}
        self.half = float(middle_half_width)
        names = list(self.bases)
        self.pair = names[:2] if len(names) >= 2 else None
        if self.pair:
            a, b = (self.bases[n] for n in self.pair)
            self.mid = (a + b) / 2
            self.axis = (a - b) / np.linalg.norm(a - b)       # points towards the first arm

    def of(self, xy) -> str:
        """'middle', or the name of the arm whose side the point is on."""
        if not self.pair:
            return next(iter(self.bases))
        s = float(np.dot(np.asarray(xy[:2], float) - self.mid, self.axis))
        if abs(s) < self.half:
            return "middle"
        return self.pair[0] if s > 0 else self.pair[1]

    def needed(self, arm: str, points) -> frozenset:
        return frozenset({arm, *(self.of(p) for p in points)})


def reach(xy, base) -> float:
    return float(np.linalg.norm(np.asarray(xy[:2], float) - np.asarray(base, float)))


BOX_SLACK = {"value": 0.0}   # how much nearer than its centre a box's drop point may be (set by the caller) [m]
# The bins' shape (set by the caller with bin_shape()): half sizes in their own frame [m] and the drop inset. A box
# turned by its "yaw" then has its drop point --drop-inset inside its wall nearest the arm, whichever side that is.
# centre_first (the simple game): the drop point is the bin's centre instead, moved only when the centre is beyond
# `reach` (bin_drop). edge_min: how near its walls the drop may go when the arm reaches no point `edge` inside them
# (None: never nearer than `edge`). pivot_reach: the reach over a bin measured from the arm's shoulder pan axis
# instead of `reach` from its base (None: `reach`).
BIN_SHAPE = {"half": None, "inset": 0.0, "centre_first": False, "reach": None, "edge": 0.0, "edge_min": None,
             "pivot_reach": None}
DROP_GRID = 0.002            # [m] the spacing of the points inside a bin tried as its drop point (bin_drop)
# [m] how far the shoulder pan axis is in front of the arm's base point (the URDF's shoulder_pan origin, x): the arm
# turns about it, so how far it reaches depends on the direction when measured from the base (models/robot/so101)
PAN_AXIS_AHEAD = 0.0388


def bin_shape(half_x, half_y, inset, centre_first=False, reach_limit=None, edge=0.0, edge_min=None,
              pivot_reach=None):
    """Set the bins' size (perception/detection.py bin_size) and --drop-inset, and BOX_SLACK for boxes without a yaw:
    the smaller half (the drop stays inside the bin however it is turned). centre_first, reach_limit [m], edge [m]:
    the drop at the bin's centre, or where the arm reaches in the bin (bin_drop); edge_min [m]: where the arm
    reaches no point `edge` inside the bin's walls, a point this far inside them will do (None: none); pivot_reach
    [m]: a drop point is in reach within this of the arm's shoulder pan axis (in_drop_reach) instead of reach_limit
    from its base."""
    BIN_SHAPE.update(half=(float(half_x), float(half_y)), inset=float(inset), centre_first=bool(centre_first),
                     reach=None if reach_limit is None else float(reach_limit), edge=float(edge or 0.0),
                     edge_min=None if edge_min is None else float(edge_min),
                     pivot_reach=None if pivot_reach is None else float(pivot_reach))
    BOX_SLACK["value"] = max(0.0, min(half_x, half_y) - inset)


def bins_from_args(args):
    """bin_shape from a game's options: --box-size / --box-height, --drop-inset, and (the simple game)
    args.drop_centre_first, args.drop_reach (None: --max-reach), args.drop_edge, args.drop_edge_min and
    args.drop_pivot_reach. The planner's
    own process (planning/planner_service.py, spawned) does not share this module's settings with the game: plan_task
    calls this too."""
    from perception.detection import bin_size

    half_x, half_y = bin_size(getattr(args, "box_size", None), getattr(args, "box_height", None))[:2]
    bin_shape(half_x, half_y, getattr(args, "drop_inset", 0.04),
              centre_first=getattr(args, "drop_centre_first", False),
              reach_limit=getattr(args, "drop_reach", None) or getattr(args, "max_reach", None),
              edge=getattr(args, "drop_edge", 0.0), edge_min=getattr(args, "drop_edge_min", None),
              pivot_reach=getattr(args, "drop_pivot_reach", None))


def bin_points(box, edge):
    """Points inside a box (TABLE xy), every DROP_GRID, at least `edge` from its walls: its rectangle turned by its
    "yaw"; without a yaw the square of its smaller half (inside it however it is turned)."""
    half_x, half_y = BIN_SHAPE["half"]
    yaw = box.get("yaw")
    if yaw is None:
        half_x = half_y = min(half_x, half_y)
    hx, hy = max(half_x - edge, 0.0), max(half_y - edge, 0.0)
    u = np.arange(-hx, hx + 1e-9, DROP_GRID) if hx > 0 else np.zeros(1)
    v = np.arange(-hy, hy + 1e-9, DROP_GRID) if hy > 0 else np.zeros(1)
    grid = np.stack(np.meshgrid(u, v), axis=-1).reshape(-1, 2)
    a = np.radians(float(yaw or 0.0))
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.asarray(box["xyz"][:2], float) + grid @ turn.T


def bin_room(box, xy):
    """How far TABLE points (n x 2; or one point) are inside a box's walls [m] (negative: outside it): to its
    rectangle turned by its "yaw"; without a yaw (its angle not known) to the circle that is inside it whatever its
    angle (the radius of its smaller half)."""
    half_x, half_y = BIN_SHAPE["half"]
    d = np.atleast_2d(np.asarray(xy, float))[:, :2] - np.asarray(box["xyz"][:2], float)
    yaw = box.get("yaw")
    if yaw is None:
        room = min(half_x, half_y) - np.linalg.norm(d, axis=1)
    else:
        a = np.radians(float(yaw))
        u, v = np.cos(a) * d[:, 0] + np.sin(a) * d[:, 1], -np.sin(a) * d[:, 0] + np.cos(a) * d[:, 1]
        room = np.minimum(half_x - np.abs(u), half_y - np.abs(v))
    return room if np.ndim(xy) > 1 else float(room[0])


def in_drop_reach(points, base):
    """Whether the arm at `base` (TABLE xy) gets its grasp point over each TABLE point (n x 2; or one point) at drop
    height: within pivot_reach of its shoulder pan axis (PAN_AXIS_AHEAD in front of the base, along TABLE x: both
    arms face it), so less far to the side (towards the other arm) than straight ahead; without pivot_reach within
    `reach` of the base (no limit: always)."""
    pts = np.atleast_2d(np.asarray(points, float))[:, :2]
    base = np.asarray(base[:2], float)
    if BIN_SHAPE.get("pivot_reach") is not None:
        ok = np.linalg.norm(pts - (base + [PAN_AXIS_AHEAD, 0.0]), axis=1) <= BIN_SHAPE["pivot_reach"] + 1e-9
    elif BIN_SHAPE["reach"] is not None:
        ok = np.linalg.norm(pts - base, axis=1) <= BIN_SHAPE["reach"] + 1e-9
    else:
        ok = np.ones(len(pts), bool)
    return ok if np.ndim(points) > 1 else bool(ok[0])


def bin_drop(box, base):
    """Where to release over a box for the arm at `base` (TABLE xy). As before: the box's centre moved towards the
    arm by box_slack (drop_point). With centre_first (bin_shape; the simple game): the box's CENTRE when it is within
    the arm's reach over a bin (in_drop_reach); else, of the points inside the box (at least `edge` from its
    walls), the one nearest the centre that is within the reach. When no point is, the whole box is looked at, not
    only the part `edge` inside its walls: with edge_min, of its points at least edge_min inside its walls (bin_room)
    that are within the reach, the one deepest inside it (then nearest its centre): a box only partly inside the
    reach is still reached when the arm gets the object over its inside, past its wall. No point at all: the one
    nearest the arm (out of reach: box_reach says the box is not reached)."""
    if not BIN_SHAPE.get("centre_first") or BIN_SHAPE["half"] is None:
        return drop_point(box["xyz"], base, box_slack(box, base))
    centre, base = np.asarray(box["xyz"][:2], float), np.asarray(base[:2], float)
    if in_drop_reach(centre, base):
        return centre
    points = bin_points(box, BIN_SHAPE["edge"])
    far = np.linalg.norm(points - base, axis=1)
    inside = points[in_drop_reach(points, base)]
    if len(inside):
        return inside[np.argmin(np.linalg.norm(inside - centre, axis=1))]
    edge_min = BIN_SHAPE.get("edge_min")
    if edge_min is not None and edge_min < BIN_SHAPE["edge"]:
        near = bin_points(box, edge_min)
        room = bin_room(box, near)
        ok = (room >= edge_min - 1e-9) & in_drop_reach(near, base)
        if ok.any():
            near, room = near[ok], room[ok]
            deepest = near[room >= room.max() - DROP_GRID / 2]
            return deepest[np.argmin(np.linalg.norm(deepest - centre, axis=1))]
    return points[np.argmin(far)]


def box_slack(box, base):
    """How far towards the arm at `base` the drop point may be from the box's centre: its wall in that direction less
    the inset, for a box with a yaw (its long and short sides differ); else BOX_SLACK."""
    if BIN_SHAPE["half"] is None or box.get("yaw") is None:
        return BOX_SLACK["value"]
    from perception.detection import bin_reach_along

    towards = np.asarray(base[:2], float) - np.asarray(box["xyz"][:2], float)
    if np.linalg.norm(towards) < 1e-9:
        return 0.0
    return max(0.0, bin_reach_along(towards, box["yaw"], *BIN_SHAPE["half"]) - BIN_SHAPE["inset"])


def drop_point(box_xy, base, slack=None):
    """Where to release over a box for the arm at `base`: the box's centre moved towards the arm by `slack` (a
    shape may land anywhere inside the box, and its near side is nearer than its centre)."""
    slack = BOX_SLACK["value"] if slack is None else slack
    box_xy, base = np.asarray(box_xy[:2], float), np.asarray(base, float)
    d = np.linalg.norm(box_xy - base)
    return box_xy if d <= 1e-9 else box_xy + (base - box_xy) / d * min(slack, d)


def box_reach(box, base) -> float:
    """Distance from the arm's base to its drop point in the box (bin_drop)."""
    return reach(bin_drop(box, base), base)


def bin_in_reach(box, base, max_reach) -> bool:
    """Whether the arm at `base` reaches its drop point in the box: within max_reach (--max-reach), or with
    centre_first within the arm's reach over a bin (in_drop_reach: the simple game's drop_pivot_reach, or
    drop_reach)."""
    if BIN_SHAPE.get("centre_first") and (BIN_SHAPE.get("pivot_reach") is not None or BIN_SHAPE["reach"] is not None):
        return in_drop_reach(bin_drop(box, base), base)
    return box_reach(box, base) <= max_reach + 1e-9
