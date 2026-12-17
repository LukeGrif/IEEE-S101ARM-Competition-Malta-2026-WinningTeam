"""The objects seen from above, as the planner and the table check need them (numpy only: no PyBullet).

    fp = footprint(mark, xy, turn_deg, margin)      # one object where it stands: a circle, or its real outline
    fp.distance(point)                              # room between a point and it [m]; negative: inside it
    table = finger_table(objects, neighbours)       # how much room a top-down grasp's fingers have at each object
    turns = peel_order(objects, neighbours, key)    # the order that takes a pile apart from its outside

An object's outline is the convex hull of its STL seen from above (hardware/gripper.py reads the STL). The camera's
angle of an object (its mark's "yaw", games/pick_and_place.py) is only used where it says how the outline is turned:
an object with parallel faces every `faces` degrees (config/grasping.yaml: a cube 90, the pentagonal prism 72). A
cube's widest half width is its diagonal (28 mm for the 40 mm cube), 8 mm more than where its faces really are: as a
circle of that radius it took the room two fingers need between it and the next object. Round objects (cylinder,
dodecahedron), objects whose angle is not known and objects put down by an arm stay circles of their widest half.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

FINGER_THICK = 0.008       # finger plate thickness [m] (as planning/pick_planner.py)
FINGER_HALF_WIDTH = 0.012  # half the finger plates' width, across the jaws' closing line [m]
FIXED_FACE = 0.030         # the fixed finger's inner face from the grasp point [m]
ROOM_STEP = 15.0           # [deg] the jaw directions looked at round an object without faces (finger_table)
SQUARE = 0.9               # a footprint with short / long side above this is turned by its faces' angle


def object_stl(mark):
    """The STL of a mark's object at its detected size (the large one when the size is unknown), or None."""
    from perception.detection import OBJECT_SIZES, OBJECT_STL_FILES

    name = mark.get("name")
    return OBJECT_SIZES.get(name, {}).get(mark.get("size", "")) or OBJECT_STL_FILES.get(name)


def _hull(points):
    """Convex hull of 2-D points, counter-clockwise (Andrew's monotone chain)."""
    pts = sorted(set(map(tuple, np.round(np.asarray(points, float), 9))))
    if len(pts) < 3:
        return np.asarray(pts, float)

    def half(seq):
        out = []
        for q in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (q[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0])) <= 1e-12:
                out.pop()
            out.append(q)
        return out

    lower, upper = half(pts), half(pts[::-1])
    return np.asarray(lower[:-1] + upper[:-1], float)


@lru_cache(maxsize=32)
def stl_outline(stl_path, faces):
    """An object model seen from above: (outline, face angle). outline: its convex hull [m], counter-clockwise,
    centred on the middle of the hull; face angle [deg, 0 - faces): the outward normal of its longest side, the angle
    the camera gives for the object standing as in its STL (perception/live.py top_face_yaw, pentagon_face_yaw)."""
    from hardware.gripper import _stl_vertices

    v = _stl_vertices(stl_path)
    scale = 1000.0 if np.ptp(v[:, 2]) > 1.0 else 1.0
    hull = _hull(v[:, :2] / scale)
    hull = hull - (hull.min(axis=0) + hull.max(axis=0)) / 2
    edges = np.roll(hull, -1, axis=0) - hull
    longest = edges[int(np.argmax(np.linalg.norm(edges, axis=1)))]
    normal = math.degrees(math.atan2(-longest[0], longest[1]))       # out of a counter-clockwise outline
    return hull, normal % float(faces)


class Footprint:
    """One object seen from above, where it stands: a circle (xy, radius), or with `polygon` (its outline's corners,
    counter-clockwise, convex) that outline; radius is then the circle round it. All of it grown by the margin."""

    def __init__(self, xy, radius, polygon=None):
        self.xy = np.asarray(xy, float)[:2]
        self.radius = float(radius)
        self.polygon = None if polygon is None else np.asarray(polygon, float)
        if self.polygon is not None:
            edges = np.roll(self.polygon, -1, axis=0) - self.polygon
            self._edges = edges
            self._lengths = np.maximum(np.linalg.norm(edges, axis=1), 1e-12)
            self._normals = np.column_stack([edges[:, 1], -edges[:, 0]]) / self._lengths[:, None]   # outward

    def distance(self, points):
        """The room [m] between point(s) (xy, or N x 2) and the object; negative: that deep inside it."""
        pts = np.atleast_2d(np.asarray(points, float))
        if self.polygon is None:
            d = np.linalg.norm(pts - self.xy, axis=1) - self.radius
        else:
            rel = pts[:, None, :] - self.polygon[None, :, :]                       # N x corners x 2
            out = np.einsum("nej,ej->ne", rel, self._normals)                      # past each side's line
            along = np.clip(np.einsum("nej,ej->ne", rel, self._edges) / self._lengths ** 2, 0.0, 1.0)
            near = np.linalg.norm(rel - along[:, :, None] * self._edges[None, :, :], axis=2).min(axis=1)
            d = np.where(out.max(axis=1) > 0.0, near, out.max(axis=1))
        return float(d[0]) if np.ndim(points) == 1 else d


def faces_of(mark):
    """config/grasping.yaml `faces` of a mark's object [deg], or None (round, or no parallel faces)."""
    from planning.pick_planner import grasp_settings

    return grasp_settings(mark.get("name"), mark.get("size")).get("faces")


def footprint(mark, xy, turn_deg=0.0, margin=0.0, shape="footprint", faces=None, radius=None):
    """A mark's (or detection's) object standing at xy as a Footprint, grown by `margin` [m]. turn_deg: the frame xy
    is in, turned from the TABLE frame the mark's yaw is in (0: the TABLE frame). shape "column": always the circle
    of its widest half (the old model). faces: config/grasping.yaml `faces` of the object (None: looked up).
    radius: a circle of this radius, whatever the object."""
    if radius is not None:
        return Footprint(xy, radius)
    if mark.get("lying") and mark.get("extent") and mark.get("yaw") is not None:
        # lying on its side (perception/lying.py): the rectangle it covers, its long side along its yaw
        across, along = (float(v) / 2 + margin for v in mark["extent"])
        if shape != "footprint":
            return Footprint(xy, math.hypot(across, along))
        a = math.radians(float(mark["yaw"]) + float(turn_deg))
        c, s_ = math.cos(a), math.sin(a)
        corners = np.array([[along, across], [-along, across], [-along, -across], [along, -across]])
        return Footprint(xy, math.hypot(across, along),
                         corners @ np.array([[c, s_], [-s_, c]]) + np.asarray(xy, float)[:2])
    stl = object_stl(mark)
    if stl is None:
        return Footprint(xy, 0.03 + margin)
    from hardware.gripper import object_footprint, object_width

    round_one = Footprint(xy, object_width(stl) / 2 + margin)
    yaw = mark.get("yaw")
    if shape != "footprint" or yaw is None or mark.get("state") == "handoff":
        return round_one
    faces = faces_of(mark) if faces is None else faces
    short, long_ = object_footprint(stl)
    if not faces or (float(faces) == 90.0 and short < SQUARE * long_):
        return round_one              # round; or not square: its angle (0-90) does not say which side is the long one
    outline, face = stl_outline(stl, float(faces))
    inner = float(np.min(np.abs(np.einsum("ej,ej->e", outline, _normals(outline)))))   # centre to its nearest side
    grown = outline * ((inner + margin) / inner)
    a = math.radians(float(yaw) + float(turn_deg) - face)
    c, s_ = math.cos(a), math.sin(a)
    return Footprint(xy, round_one.radius, grown @ np.array([[c, s_], [-s_, c]]) + np.asarray(xy, float)[:2])


def _normals(outline):
    edges = np.roll(outline, -1, axis=0) - outline
    return np.column_stack([edges[:, 1], -edges[:, 0]]) / np.maximum(np.linalg.norm(edges, axis=1), 1e-12)[:, None]


# --------------------------------------------------------------------------------- the room around an object's grasp
def _finger_points(xy, half_fixed, half_moving, angles_deg):
    """Where the two fingers of a top-down grasp come down beside an object, for each jaw direction (deg: from the
    fixed finger to the moving one): angles x 6 x 2 (three points across each finger). The object reaches half_fixed
    towards the fixed finger and half_moving towards the moving one; the fixed finger is no nearer the grasp point
    than it is on the gripper."""
    out = []
    for a in np.radians(angles_deg):
        axis = np.array([math.cos(a), math.sin(a)])
        side = np.array([-axis[1], axis[0]])
        fixed = np.asarray(xy, float) - axis * (max(half_fixed, FIXED_FACE) + FINGER_THICK / 2)
        moving = np.asarray(xy, float) + axis * (half_moving + FINGER_THICK / 2)
        out.append([f + side * k * FINGER_HALF_WIDTH for f in (fixed, moving) for k in (-1.0, 0.0, 1.0)])
    return np.asarray(out, float)


def jaw_directions(obj):
    """(the jaw directions [deg, fixed finger -> moving] a top-down grasp of this object may have, how far it reaches
    towards the fixed finger, and towards the moving one [m]). An object with faces whose angle the camera gives
    (config/grasping.yaml faces): the fixed finger flat on a face (a cube: its four faces; the pentagonal prism: its
    five, the moving finger on the corner opposite); any other: every ROOM_STEP degrees, its widest half both ways."""
    from hardware.gripper import object_width

    if obj.get("lying") and obj.get("extent") and obj.get("yaw") is not None:
        half = float(obj["extent"][0]) / 2                           # the jaws close across it, not along it
        return (float(obj["yaw"]) + np.array([90.0, 270.0])) % 360.0, half, half
    stl = object_stl(obj)
    half = object_width(stl) / 2 if stl is not None else 0.03
    faces, yaw = faces_of(obj), obj.get("yaw")
    if not faces or yaw is None or stl is None:
        return np.arange(0.0, 360.0, ROOM_STEP), half, half
    sides = int(round(360.0 / float(faces)))
    across = half * math.cos(math.pi / sides)                    # its centre to a face
    # the fixed finger on the face whose outward normal is yaw + k faces: the jaws point the other way
    return (float(yaw) + float(faces) * np.arange(sides) + 180.0) % 360.0, across, across if sides % 2 == 0 else half


def finger_table(objects, neighbours, margin=0.0):
    """room[i][j, a, f]: the room [m] between finger f (0 the fixed one, 1 the moving one) of a top-down grasp of
    objects[i] with the jaws along its a-th direction (jaw_directions) and neighbours[j] (inf for the object itself).
    Both: detections or marks, TABLE frame."""
    prints = [footprint(n, np.asarray(n["xyz"], float)[:2], margin=margin) for n in neighbours]
    table = []
    for obj in objects:
        angles, half_fixed, half_moving = jaw_directions(obj)
        points = _finger_points(np.asarray(obj["xyz"], float)[:2], half_fixed, half_moving, angles)
        room = np.full((len(neighbours), len(angles), 2), np.inf)
        for j, (n, fp) in enumerate(zip(neighbours, prints)):
            if n is not obj:
                room[j] = fp.distance(points.reshape(-1, 2)).reshape(len(angles), 2, 3).min(axis=2) - FINGER_THICK / 2
        table.append(room)
    return table


def crowding(table, i, present, free=0.006):
    """How much room [m] the two fingers lack at object i among the neighbours `present` (a boolean per neighbour):
    for each finger what it has less than `free`, the two added, in the jaw direction where that is least. 0: both
    fingers come down with `free` of room (an object at the outside of a pile lacks it for one finger, one inside
    it for both)."""
    if not np.any(present):
        return 0.0
    room = table[i][present].min(axis=0)                         # directions x fingers
    return float(np.clip(free - room, 0.0, None).sum(axis=1).min())


def peel_order(objects, neighbours, key, free=0.006, step=0.005):
    """The order that takes a pile apart from its outside: each turn, of the objects left, the one with the smallest
    (key's first part, how crowded, the rest of key); it is then gone for the others' room. How crowded: 0 with at
    least `free` [m] of room for both fingers, else 1, 2, ... per `step` [m] they lack (crowding). key(i) -> a tuple (e.g.
    known / missed / new, then the points). Returns each object's turn (0 first). neighbours: every object on the
    table, the objects themselves included (the others stay where they are: another arm's)."""
    table = finger_table(objects, neighbours)
    at = {id(n): j for j, n in enumerate(neighbours)}
    present = np.ones(len(neighbours), bool)
    left, turns = list(range(len(objects))), [0] * len(objects)

    def crowded(i):
        lack = crowding(table, i, present, free)
        return 0 if lack <= 0.0 else 1 + int(lack / step)

    for turn in range(len(objects)):
        best = min(left, key=lambda i: (key(i)[0], crowded(i), *key(i)[1:]))
        turns[best] = turn
        left.remove(best)
        if id(objects[best]) in at:
            present[at[id(objects[best])]] = False
    return turns
