"""Finding the cloths on the table: where each is, its four corners, how far it is folded. Colour finds where each
cloth is; a learned segmentation model (SAM: perception/cloth/sam.py) then gives its outline (step 3b).

    result = detect(image, settings)                 # or detect(image, settings, view=TopView(...), depth=...)
    for cloth in result.cloths:
        cloth.corners_mm, cloth.corner_status, cloth.state, cloth.size_mm, cloth.colour

The steps:
  1. the tape (perception/cloth/tape.py): the top view in millimetres, in every picture
  2. the table: its colour is learnt from a band along the tape (TABLE_BAND just inside and just outside it: cloths
     may cover most of the inside, rarely most of that 2.5 m band), as a point in CIELAB's a*b* plane (colour without
     brightness: a shadow, glare or a dimmer room changes L*, hardly a*b*): the most common colour there (the peak
     of an a*b* histogram). A pixel is cloth when its a*b* is farther from the
     table's than the table's own spread (its 99th percentile) x table.spread_factor, and at least table.min_chroma.
     A colour cast of the room's light moves the table's a*b* as much as the cloth's: it does not matter. The tape
     (dark and grey) and a cloth's white care label are not cloth by colour; the label's hole is filled.
  3. the cloths: the connected cloth regions bigger than shapes.min_area_mm2 and mostly inside the tape (not the
     arms). A region is split by colour (k-means on its a*b*) only where two colours more than shapes.merge_colour
     apart meet with a sharp edge: two cloths touching; a cloth lit unevenly drifts in colour smoothly and stays
     whole. Two touching cloths of one colour stay one region (noted when it is bigger than a cloth).
  3b. each cloth's outline: SAM (MobileSAM, models/mobile_sam.pt) is given the top view and the box round the
     cloth's region and returns its outline; used where it agrees with the region, else the region's own outline.
  4. each cloth's shape: its outline's smallest rectangle gives its size; within shapes.size_tolerance of
     300 x 300 / 300 x 150 / 150 x 150 mm it is "flat" / "half" / "quarter" (folded), else "unknown" (lifted,
     crumpled, partly hidden). The corners: the outline simplified to a polygon; when that is a quadrilateral, its
     vertices ("seen"). Otherwise the known size completes it: from each right-angled corner of the outline and its
     two edges, a rectangle of each folded size is laid on; the one covering the region best wins: its corners on
     the outline are "seen", the others "inferred".
  5. with the ZED's depth (perception/cloth/depth.py): which corners are on the table and which are lifted.

The arms (exclude: a mask of the picture where an arm is, from their joint angles: perception/arm_model.py) are
never cloth and never table: they are left out of the table's colour, out of every cloth, and a cloth they cross or
cover is still one cloth: its pieces either side of an arm are joined through the arm, the part under the arm is
counted as cloth when it lies within the visible pieces' hull, the known size is laid on without counting what the
arm hides against it, and corners under an arm are marked "hidden".

Known colours (colours.known, the competition's four cloths: rules v0.8 5.8.1.115): when given, every cloth pixel
is labelled with the known colour nearest its hue (its a*b* direction from the table's, so the room's light and the
table's own tint cancel out), within colours.max_hue_error; each colour is its own cloth. Two cloths touching are
then always two cloths, and each cloth is named by its colour. Pixels near no known colour are split as before.

Everything is in the top view's millimetres (tape.py TopView: X along the tape's long side, Y along its short side);
corners_table converts to the TABLE frame the arms use.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from perception.cloth.tape import TopView, find_tape


@dataclass
class Cloth:
    id: int
    colour: str                      # an approximate name from its hue ("orange", "light blue", ...)
    lab: tuple                       # mean L*, a*, b*
    area_mm2: float
    corners_mm: np.ndarray           # 4 x 2, clockwise from the one nearest the view's top left
    corner_status: list              # per corner: "seen" (on the outline), "inferred" (from the known size),
                                     # "hidden" (under an arm), with depth "lifted"
    centre_mm: np.ndarray
    yaw_deg: float                   # the long side's direction in the top view [0, 180)
    size_mm: tuple                   # the fitted rectangle's (long, short) sides
    state: str                       # flat, half, quarter, unknown
    fill: float                      # region area / its rectangle's area: ~1 for a neat fold
    fit_error_mm: float              # mean distance of the outline from the rectangle's sides
    corners_table: np.ndarray = None  # 4 x 2, TABLE frame [m]
    corner_height_mm: list = None     # with depth: each corner's height over the table
    lifted: bool = False              # with depth: part of it held up
    ground_corners_mm: list = None    # with depth, when lifted: the true cloth corners still on the table
    highest_mm: tuple = None          # with depth, when lifted: the highest point's (x, y) over the table and height
    lifted_corners: list = None       # with depth, when lifted: up to two lifted corners' (x, y) over the table, height
    notes: list = field(default_factory=list)
    mask: np.ndarray = field(default=None, repr=False)   # top-view mask
    outline_by: str = "colour"                            # whose outline it is: "sam" (the learned model) or "colour"
    outline_mm: np.ndarray = field(default=None, repr=False)

    def summary(self):
        return {"id": self.id, "colour": self.colour, "state": self.state,
                "size_mm": [round(v) for v in self.size_mm], "centre_mm": [round(v) for v in self.centre_mm],
                "yaw_deg": round(self.yaw_deg, 1),
                "corners_mm": [[round(v) for v in c] for c in self.corners_mm], "corner_status": self.corner_status,
                "fill": round(self.fill, 3), "fit_error_mm": round(self.fit_error_mm, 1), "lifted": self.lifted,
                "corner_height_mm": None if self.corner_height_mm is None else
                [None if h is None else round(h) for h in self.corner_height_mm],
                "ground_corners_mm": None if self.ground_corners_mm is None else
                [[round(v) for v in p] for p in self.ground_corners_mm],
                "highest_mm": None if self.highest_mm is None else [round(v) for v in self.highest_mm],
                "lifted_corners": None if self.lifted_corners is None else
                [[round(v) for v in p] for p in self.lifted_corners],
                "notes": self.notes}


@dataclass
class Result:
    view: TopView
    cloths: list
    table_ab: tuple
    threshold: float
    top: np.ndarray = field(repr=False, default=None)            # the top view (BGR)
    cloth_mask: np.ndarray = field(repr=False, default=None)     # every cloth pixel
    tape_found: bool = True
    hidden: np.ndarray = field(repr=False, default=None)         # the top view's pixels under an arm
    exclude: np.ndarray = field(repr=False, default=None)        # the picture's pixels under an arm


# ---------------------------------------------------------------------------------------------- the table
TABLE_WINDOW = 10.0          # a*b* units: the table's colour spread is measured within this of its peak
TABLE_BAND = 50.0            # mm: the table is learnt from a band this wide just inside and just outside the tape


def table_model(lab, region, s):
    """(table a*b* centre, threshold) from the pixels of `region`. The table is the most common colour there (the
    peak of a smoothed a*b* histogram: cloths cover less of the inside of the tape than the table does, even when
    they cover almost half of it); its spread is the 99th percentile of the distances within TABLE_WINDOW of it."""
    a, b = lab[..., 1][region], lab[..., 2][region]
    hist, ae, be = np.histogram2d(a, b, bins=128, range=[[-64, 64], [-64, 64]])
    hist = cv2.GaussianBlur(hist.astype(np.float32), (0, 0), 1.5)
    i, j = np.unravel_index(np.argmax(hist), hist.shape)
    ab = np.array([(ae[i] + ae[i + 1]) / 2, (be[j] + be[j + 1]) / 2])
    d = np.hypot(a - ab[0], b - ab[1])
    near = d < TABLE_WINDOW
    ab = np.array([np.median(a[near]), np.median(b[near])])          # refined
    d = np.hypot(a - ab[0], b - ab[1])
    spread = float(np.percentile(d[d < TABLE_WINDOW], 99))
    return ab, max(float(s["table"]["min_chroma"]), spread * float(s["table"]["spread_factor"]))


def fill_holes(mask):
    out = mask.astype(np.uint8).copy()
    contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, 1, cv2.FILLED)
    return out.astype(bool)


def split_by_colour(region, lab, s, ppm):
    """A cloth region split where two colours meet (two cloths touching), or [region]. k-means (k = 2 ..
    cloth.max_count) on its pixels' a*b*; a split counts only when the colours are more than shapes.merge_colour apart
    AND change sharply where the parts meet (the pixels just either side of the border differ by most of that): a
    cloth lit unevenly drifts in colour smoothly across it and stays whole."""
    sep = float(s["shapes"]["merge_colour"])
    a, b = lab[..., 1][region], lab[..., 2][region]
    data = np.column_stack([a, b]).astype(np.float32)
    rng = np.random.default_rng(0)
    sample = data if len(data) <= 30000 else data[rng.choice(len(data), 30000, replace=False)]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
    cv2.setRNGSeed(0)                         # k-means' starts: the same answer for the same picture, every time
    best = [region]
    band = max(2, int(round(4 * ppm)))
    for k in range(2, int(s["cloth"]["max_count"]) + 1):
        if len(sample) < 50 * k:
            break
        _, _, centres = cv2.kmeans(sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        gaps = [np.linalg.norm(centres[i] - centres[j]) for i in range(k) for j in range(i + 1, k)]
        if min(gaps) <= sep:
            break
        dist = np.stack([np.hypot(lab[..., 1] - c[0], lab[..., 2] - c[1]) for c in centres])
        nearest = np.argmin(dist, axis=0)
        parts = [region & (nearest == i) for i in range(k)]
        sharp = True
        for i in range(k):
            for j in range(i + 1, k):
                ring_i = parts[i] & cv2.dilate(parts[j].astype(np.uint8), np.ones((band, band), np.uint8)).astype(bool)
                ring_j = parts[j] & cv2.dilate(parts[i].astype(np.uint8), np.ones((band, band), np.uint8)).astype(bool)
                if ring_i.sum() < 20 or ring_j.sum() < 20:
                    continue                                   # not touching: nothing to compare
                far_i = parts[i] & ~cv2.dilate(parts[j].astype(np.uint8), np.ones((4 * band, 4 * band), np.uint8)).astype(bool)
                far_j = parts[j] & ~cv2.dilate(parts[i].astype(np.uint8), np.ones((4 * band, 4 * band), np.uint8)).astype(bool)
                if far_i.sum() < 20 or far_j.sum() < 20:
                    sharp = False
                    break
                near_gap = np.hypot(*(np.array([lab[..., 1][ring_i].mean() - lab[..., 1][ring_j].mean(),
                                                lab[..., 2][ring_i].mean() - lab[..., 2][ring_j].mean()])))
                far_gap = np.hypot(*(np.array([lab[..., 1][far_i].mean() - lab[..., 1][far_j].mean(),
                                               lab[..., 2][far_i].mean() - lab[..., 2][far_j].mean()])))
                if near_gap < 0.6 * far_gap:                    # a gradual drift, not an edge
                    sharp = False
                    break
            if not sharp:
                break
        if not sharp:
            break
        best = parts
    return best


def known_colours(s):
    """[(name, hue [rad])] of the known cloth colours (colours.known: name -> [a*, b*] relative to the table), or []
    (colours.use false: the colours are learnt from each picture, as before)."""
    c = s.get("colours") or {}
    known = (c.get("known") or {}) if c.get("use", True) else {}
    return [(str(n), math.atan2(float(ab[1]), float(ab[0]))) for n, ab in known.items()]


def split_known(region, rel_a, rel_b, known, s):
    """[(name or None, mask)]: the region's pixels labelled with the known colour nearest their hue (rel_a, rel_b:
    a*b* relative to the table), within colours.max_hue_error; pixels near none of them under None."""
    max_err = math.radians(float((s.get("colours") or {}).get("max_hue_error", 40.0)))
    hue = np.arctan2(rel_b, rel_a)
    errs = np.stack([np.abs((hue - h + np.pi) % (2 * np.pi) - np.pi) for _, h in known])
    nearest = np.argmin(errs, axis=0)
    ok = np.min(errs, axis=0) <= max_err
    out = [(name, region & ok & (nearest == i)) for i, (name, _) in enumerate(known)]
    out.append((None, region & ~ok))
    return [(n, m) for n, m in out if m.any()]


def colour_name(lab):
    """An approximate name for a CIELAB colour (for people and logs only; the code uses the numbers)."""
    L, a, b = lab
    chroma = math.hypot(a, b)
    if chroma < 5:
        return "grey" if L < 80 else "white"
    hue = math.degrees(math.atan2(b, a)) % 360
    names = [(20, "pink"), (45, "red"), (70, "orange"), (112, "yellow"), (165, "green"), (215, "teal"),
             (275, "blue"), (330, "purple"), (360, "pink")]
    name = next(n for limit, n in names if hue < limit)
    return ("light " + name) if (L > 75 and chroma < 35 and name not in ("yellow",)) else name


# ---------------------------------------------------------------------------------------------- shapes
def order_corners(c):
    """Clockwise (in the view: X right, Y down) from the corner nearest the top left."""
    c = np.asarray(c, float)
    centre = c.mean(axis=0)
    angles = np.arctan2(c[:, 1] - centre[1], c[:, 0] - centre[0])
    c = c[np.argsort(angles)]
    start = int(np.argmin(c[:, 0] + c[:, 1]))
    return np.roll(c, -start, axis=0)


def rect_polygon(origin, u, v, a, b):
    return np.array([origin, origin + u * a, origin + u * a + v * b, origin + v * b])


def coverage(poly, mask, ppm, view, hidden=None):
    """IoU of a polygon (mm) with a mask (top view px), not counting the pixels an arm hides (`hidden`)."""
    canvas = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(canvas, [np.rint(view.to_px(poly)).astype(np.int32)], 1)
    poly_px = canvas > 0
    if hidden is not None:
        poly_px, mask = poly_px & ~hidden, mask & ~hidden
    inter = np.logical_and(poly_px, mask).sum()
    union = np.logical_or(poly_px, mask).sum()
    return inter / max(union, 1)


def under_arm(region, hidden):
    """region plus the arm's pixels within the region's convex hull: a cloth an arm lies across, whole again."""
    if hidden is None or not hidden.any():
        return region
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return region
    hull = np.zeros(region.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.vstack(contours)), 1)
    return region | (hidden & (hull > 0))


def components(mask, link=None):
    """The connected parts of mask (bool arrays); with `link` (the arms' pixels), parts touching one arm are one:
    a cloth an arm lies across stays one cloth."""
    joined = mask if link is None else (mask | link)
    n, labels = cv2.connectedComponents(joined.astype(np.uint8))
    out = []
    for j in range(1, n):
        part = (labels == j) & mask
        if part.any():
            out.append(part)
    return out


def fit_shape(mask, view, s, hidden=None):
    """(corners mm 4 x 2, statuses, size (long, short), state, yaw, fill, fit error, outline mm, notes). hidden: the
    top view's pixels under an arm (the mask already includes those within its hull: under_arm)."""
    side = 1000.0 * float(s["cloth"]["side"])
    tol = 1000.0 * float(s["shapes"]["size_tolerance"])
    sizes = {"flat": (side, side), "half": (side, side / 2), "quarter": (side / 2, side / 2)}
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    outline = view.to_mm(contour.reshape(-1, 2).astype(float))
    area = cv2.contourArea(outline.astype(np.float32))
    (cx, cy), (w, h), angle = cv2.minAreaRect(outline.astype(np.float32))
    long, short = max(w, h), min(w, h)
    yaw = (angle if w >= h else angle + 90.0) % 180.0
    state = next((name for name, (a, b) in sizes.items() if abs(long - a) <= tol and abs(short - b) <= tol),
                 "unknown")
    notes = []
    if long * short > 1.6 * side * side:
        notes.append("bigger than one cloth: two cloths of one colour touching?")
    hull = cv2.convexHull(outline.astype(np.float32))
    poly = cv2.approxPolyDP(hull, 0.035 * math.sqrt(max(area, 1.0)), True).reshape(-1, 2)
    rect = cv2.boxPoints(((cx, cy), (w, h), angle))
    near_arm = None
    if hidden is not None and hidden.any():
        grow = max(3, int(round(6 * view.ppm)))
        near_arm = cv2.dilate(hidden.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) > 0
        if (near_arm & mask & ~hidden).any():
            # an arm covers part of its outline: the outline's rectangle is cut short there (yet within the size
            # tolerance); lay the known size on from a corner the arm does not touch instead
            done = complete_from_corner(outline, mask, view, sizes, s, hidden, near_arm)
            if done[2] is not None:
                corners, statuses, state = done
                poly = None
    if poly is None:
        notes.append(f"{state}: laid on from a corner the arm does not cover")
    elif len(poly) == 4 and state != "unknown":
        corners = poly.astype(float)
        statuses = ["seen"] * 4
    elif state != "unknown":
        corners = rect.astype(float)
        statuses = ["seen" if np.min(np.linalg.norm(outline - c, axis=1)) < 0.06 * side else "inferred"
                    for c in corners]
    else:
        corners, statuses, completed = complete_from_corner(outline, mask, view, sizes, s, hidden, near_arm)
        if completed is not None:
            state = completed
            notes.append(f"partly hidden or lifted: completed as {completed} from its visible corner")
        else:
            corners = rect.astype(float)
            statuses = ["inferred"] * 4
            notes.append("no known shape: the outline's rectangle only")
    if statuses is not None and statuses.count("seen") == 4:
        corners = order_corners(corners)
    else:
        corners = order_corners(corners)
        statuses = ["seen" if np.min(np.linalg.norm(outline - c, axis=1)) < max(12.0, 0.05 * side) else "inferred"
                    for c in corners]
    statuses = list(statuses)
    if hidden is not None and hidden.any():
        rows, cols = hidden.shape
        for i, c in enumerate(corners):
            x, y = np.rint(view.to_px(c)).astype(int)
            if 0 <= y < rows and 0 <= x < cols and hidden[y, x]:
                statuses[i] = "hidden"
        if "hidden" in statuses:
            notes.append(f"{statuses.count('hidden')} corner(s) under an arm")
    # how far the outline strays from the fitted rectangle's sides
    edges = [(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    cross = lambda e, r: e[0] * r[:, 1] - e[1] * r[:, 0]
    dist = np.min(np.stack([np.abs(cross(q - p, outline - p)) / max(np.linalg.norm(q - p), 1e-6)
                            for p, q in edges]), axis=0)
    fill = area / max(cv2.contourArea(corners.astype(np.float32)), 1.0)
    return corners, statuses, (long, short), state, yaw, fill, float(np.mean(dist)), outline, notes


def complete_from_corner(outline, mask, view, sizes, s, hidden=None, near_arm=None):
    """The known size laid on from a right-angled corner of the outline: (corners, statuses, state) of the best
    covering rectangle, or (None, None, None). Pixels under an arm (hidden) do not count against it; a corner next
    to an arm (near_arm: where the outline is the arm's edge, not the cloth's) is not a corner to start from."""
    poly = cv2.approxPolyDP(outline.astype(np.float32), 0.02 * cv2.arcLength(outline.astype(np.float32), True),
                            True).reshape(-1, 2).astype(float)
    best = (0.0, None, None)
    n = len(poly)
    for i in range(n):
        p, prev, nxt = poly[i], poly[i - 1], poly[(i + 1) % n]
        u, v = nxt - p, prev - p
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        if lu < 40 or lv < 40:
            continue
        u, v = u / lu, v / lv
        if abs(float(u @ v)) > math.sin(math.radians(20)):          # not about a right angle
            continue
        if near_arm is not None:
            x, y = np.rint(view.to_px(p)).astype(int)
            if 0 <= y < near_arm.shape[0] and 0 <= x < near_arm.shape[1] and near_arm[y, x]:
                continue                                            # the arm's edge, not the cloth's
        for name, (a, b) in sizes.items():
            for la, lb in ((a, b), (b, a)):
                if la < 0.6 * lu or lb < 0.6 * lv:                  # the visible edges must fit on it
                    continue
                cand = rect_polygon(p, u, v, la, lb)
                score = coverage(cand, mask, view.ppm, view, hidden)
                if score > best[0]:
                    best = (score, cand, name)
    if best[1] is None or best[0] < 0.5:
        return None, None, None
    return best[1], None, best[2]


# ---------------------------------------------------------------------------------------------- detect
def detect(image, s, view=None, depth=None, exclude=None, find=True):
    """The cloths in a picture (BGR). view: a TopView to use when the tape is not found (e.g. the last good one);
    depth: perception/cloth/depth.py HeightMap or None; exclude: bool mask of the picture (H x W) where the arms
    are (perception/arm_model.py ArmModel.mask), or None; find=False: use `view` as it is, without looking for
    the tape again (it does not move: the live view looks for it every few seconds only). Returns a Result (cloths
    empty when there is no view)."""
    tape_found = True
    corners = find_tape(image) if (find or view is None) else None
    if corners is not None:
        view = TopView(corners, s, image.shape)
    elif view is not None and not find:
        view.image_shape = image.shape
    elif view is None:
        return Result(view=None, cloths=[], table_ab=(0, 0), threshold=0.0, tape_found=False)
    else:
        tape_found = False
        view.image_shape = image.shape
    top = view.warp(image)
    valid = view.valid()
    hidden = None
    if exclude is not None and exclude.any():
        hidden = view.warp(exclude.astype(np.uint8) * 255, cv2.INTER_NEAREST) > 0
        valid = valid & ~hidden
    lab = cv2.cvtColor(top, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    X, Y = view.size
    ppm = view.ppm
    yy, xx = np.mgrid[0:top.shape[0], 0:top.shape[1]]
    mm_x, mm_y = xx / ppm - view.margin, yy / ppm - view.margin
    tape_w = 1000.0 * float(s["tape"]["width"])
    # the table is learnt from a band along the tape, just inside and just outside it (cloths may cover most of
    # the inside of the tape, rarely most of this 2.5 m band)
    def within(grow):
        return (mm_x > -grow) & (mm_x < X + grow) & (mm_y > -grow) & (mm_y < Y + grow)
    clear = tape_w / 2 + 8.0
    band = ((within(-clear) & ~within(-clear - TABLE_BAND)) | (within(clear + TABLE_BAND) & ~within(clear))) & valid
    ab0, threshold = table_model(lab, band, s)
    d = np.hypot(lab[..., 1] - ab0[0], lab[..., 2] - ab0[1])
    cloth = (d > threshold) & valid
    k = max(3, int(round(5 * ppm)))
    cloth = cv2.morphologyEx(cloth.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    cloth = cv2.morphologyEx(cloth, cv2.MORPH_CLOSE, np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)
    if hidden is not None:
        cloth &= ~hidden                                      # closing must not grow cloth into an arm
    cloths, found = [], []                                    # found: (the cloth's region, as cut, its colour's name)
    min_area = float(s["shapes"]["min_area_mm2"]) * ppm * ppm
    inside = view.inside(np.column_stack([mm_x.ravel(), mm_y.ravel()]), grow=0.0).reshape(cloth.shape)
    # within an arm's reach counts as inside: a cloth the arms can reach is folded wherever it lies, in the tape or not
    inside = inside | reachable(view, mm_x, mm_y, s)
    known = known_colours(s)
    rel_a, rel_b = lab[..., 1] - ab0[0], lab[..., 2] - ab0[1]
    beyond = ~view.valid()                                    # past the edge of the picture
    for region in components(cloth, hidden):
        if region.sum() < min_area:
            continue
        region = fill_holes(region)
        if hidden is not None:
            region &= ~hidden                                # an arm over a cloth is a hole, not cloth
        labelled = split_known(region, rel_a, rel_b, known, s) if known else [(None, region)]
        outside_ok = bool(known) and bool((s.get("colours") or {}).get("ignore_inside", False))
        if not outside_ok and (region & inside).sum() < float(s["shapes"].get("min_inside", 0.4)) * region.sum():
            continue                                         # (nearly) all outside the tape: not a cloth
        for name, coloured in labelled:
            parts = [coloured] if name is not None else split_by_colour(coloured, lab, s, ppm)
            for part in parts:
                part = cv2.morphologyEx(part.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)).astype(bool)
                for piece in components(part, hidden):
                    if piece.sum() < min_area:
                        continue
                    if name is None and outside_ok and \
                            (piece & inside).sum() < float(s["shapes"].get("min_inside", 0.4)) * piece.sum():
                        continue                             # an unknown colour outside the tape: not a cloth
                    found.append((fill_holes(piece) & (~hidden if hidden is not None else True), piece, name))
    # each cloth's outline from the learned model (perception/cloth/sam.py: SAM, given the box round the region the
    # colour found); where it does not agree with that region, or there is no model, the colour's own outline
    from perception.cloth import sam

    regions = [region for region, _, _ in found]
    if sam.use(s) == "outline":                              # in the look: the corners from SAM's outline
        outlines = sam.refine(top, regions, s, hidden, ppm)
    else:                                                    # the colour's outline; SAM, if on, checks beside it
        outlines = [(region, "colour") for region in regions]
        if sam.use(s) == "background":
            sam.check_later(top, regions, s, hidden, ppm)
    for (region, piece, name), (outline, by) in zip(found, outlines):
        cloth_ = _cloth(len(cloths), outline, lab, view, s, ab0, hidden, name=name)
        cloth_.outline_by = by
        cloths.append(cloth_)
        cut_off(cloth_, piece, beyond, ppm)
    cloths.sort(key=lambda c: (c.centre_mm[0], c.centre_mm[1]))
    for i, c in enumerate(cloths):
        c.id = i
    if depth is not None:
        from perception.cloth.depth import annotate

        annotate(cloths, depth, view, s)
    return Result(view=view, cloths=cloths, table_ab=tuple(map(float, ab0)), threshold=threshold, top=top,
                  cloth_mask=cloth, tape_found=tape_found, hidden=hidden, exclude=exclude)


def reachable(view, mm_x, mm_y, s):
    """The top view's pixels within shapes.reach [m] of either follower's base (TABLE frame; the rules' reach area is
    500 mm round each arm): a cloth there counts as on the table like one inside the tape. False everywhere with
    shapes.reach null or 0 (inside the tape only, as before)."""
    radius = float(s["shapes"].get("reach") or 0.0)
    if radius <= 0.0:
        return np.zeros(mm_x.shape, bool)
    from core import arms as arm_config

    table = view.mm_to_table(np.column_stack([mm_x.ravel(), mm_y.ravel()]))
    near = np.zeros(len(table), bool)
    for arm in arm_config.followers():
        b = arm_config.base(arm)
        near |= np.hypot(table[:, 0] - float(b["x"]), table[:, 1] - float(b["y"])) <= radius
    return near.reshape(mm_x.shape)


def cut_off(cloth, region, beyond, ppm, min_mm=20.0):
    """A cloth running off the edge of the picture: its size and shape are not known (part of it is not seen), so
    its state is "unknown" (not "half" or "quarter" from the part that is seen), with a note."""
    k = max(3, int(round(4 * ppm)))
    grown = cv2.dilate(region.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    if (grown & beyond).sum() >= min_mm * ppm:
        if cloth.state != "unknown":
            cloth.notes.append(f"runs off the edge of the picture: not {cloth.state} (only part of it is seen)")
        else:
            cloth.notes.append("runs off the edge of the picture (only part of it is seen)")
        cloth.state = "unknown"


def _cloth(i, region, lab, view, s, table_ab=(0.0, 0.0), hidden=None, name=None):
    """region: the cloth's visible pixels (top view); the shape is fitted with the arm's pixels within its hull."""
    corners, statuses, size, state, yaw, fill, err, outline, notes = fit_shape(under_arm(region, hidden), view, s,
                                                                                hidden)
    mean = tuple(float(np.mean(lab[..., c][region])) for c in range(3))
    relative = (mean[0], mean[1] - table_ab[0], mean[2] - table_ab[1])    # the room's colour cast taken out
    return Cloth(id=i, colour=name or colour_name(relative), lab=mean, area_mm2=float(region.sum()) / view.ppm ** 2,
                 corners_mm=corners, corner_status=statuses, centre_mm=corners.mean(axis=0), yaw_deg=yaw,
                 size_mm=size, state=state, fill=fill, fit_error_mm=err,
                 corners_table=view.mm_to_table(corners), notes=notes, mask=region, outline_mm=outline)
