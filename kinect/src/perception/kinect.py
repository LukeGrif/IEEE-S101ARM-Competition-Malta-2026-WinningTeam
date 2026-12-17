"""The other team's workspace seen by the Kinect (hardware/kinect.py): what is in a depth band kept, the table
found, and what stands on it labelled by its size and colour: pole (the H frame's), the other team's arms (a pair
about arm_gap apart), block, tower (red or blue); the regions tracked from frame to frame. Their arms' bases give
their origin, and a tower is placed in OUR TABLE frame from there (opponent_origin: where their origin is in ours).

    from perception.kinect import Pipeline, Rules, OpponentLock
    pipe = Pipeline(Rules(), min_mm=1200, max_mm=None)
    seen = pipe.step(depth_mm, bgr, accel)        # .objects (tracked), .mask, .steady, .plane, .up
    lock = OpponentLock(frames=30)
    lock.add(seen.objects)                        # until lock.locked: their two arms' bases averaged
    xy = lock.to_table(tower["foot"], origin_xy=(0.80, 0.0))   # the tower in our TABLE frame [m]

    KinectWatch(kinect, settings).start()         # all of that in a thread; .target() for the thrower

Used by the final's thrower (games/final/thrower.py, thrower.aim: kinect) and the viewer (dev/kinect/kinect_view.py).
"""
from __future__ import annotations

import math
import threading
import time

import cv2
import numpy as np

from hardware.kinect import CX, CY, FX, FY


def depth_colour(depth_mm, near=400, far=4000):
    """Depth [mm] -> a colour picture: near red, far blue, no reading black."""
    d = np.clip((depth_mm.astype(np.float32) - near) / (far - near), 0, 1)
    img = cv2.applyColorMap((255 * (1 - d)).astype(np.uint8), cv2.COLORMAP_JET)
    img[depth_mm == 0] = 0
    return img


def far_mask(depth_mm, min_mm, max_mm=None, open_px=5):
    """True where the depth is at least min_mm and (max_mm given) at most max_mm (a reading: 0 = none is masked
    out too), with speckle smaller than open_px removed and small no-reading holes inside the kept part filled (a
    reading outside the band is never filled)."""
    mask = (depth_mm > 0) & (depth_mm >= min_mm)
    if max_mm:
        mask &= depth_mm <= max_mm
    if open_px > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)
        closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
        mask |= closed & (depth_mm == 0)
    return mask


def pixel_points(depth_mm):
    """Every pixel as a point [m] in the camera frame (x right, y down, z forward): (H, W, 3)."""
    v, u = np.mgrid[0:depth_mm.shape[0], 0:depth_mm.shape[1]]
    z = depth_mm.astype(np.float32) / 1000.0
    return np.stack([(u - CX) * z / FX, (v - CY) * z / FY, z], -1)


def camera_up(accel):
    """Up in the camera frame (x right, y down, z forward) from the Kinect's accelerometer, or None when there is no
    sensible reading. freenect gives it with y up and z forward (tilted up 10 deg it read y +9.20, z +1.62)."""
    if accel is None:
        return None
    a = np.asarray(accel, dtype=float)
    g = np.linalg.norm(a)
    if not 7.0 < g < 12.5:                               # moving, or no reading
        return None
    return np.array([-a[0], -a[1], a[2]]) / g


def clean_edges(depth_mm, rel=0.03):
    """No reading where the depth differs from its 3x3 median by more than rel of it: the Kinect's 'flying pixels'
    along the edges of things (a depth between the thing and what is behind it)."""
    med = cv2.medianBlur(depth_mm.astype(np.uint16), 3).astype(np.float32)
    d = depth_mm.astype(np.float32)
    out = depth_mm.copy()
    out[np.abs(d - med) > rel * np.maximum(med, 1.0)] = 0
    return out


def level_table(sample, up, tol=0.01, max_tilt_deg=20.0, min_share=0.03):
    """The table with up known: the lowest height (along up) where many points sit at once (a sharp peak in
    the heights: a wall spreads over all of them), its tilt refined by least squares on the points there; when no
    such peak (the table edge-on gives almost no depth), a level plane through the lowest things seen. The table is
    always below the camera (by below [m] at least): a level above it (the tops of cubes, seen from a Kinect a few cm
    over the table) is never taken, and the normal is always up (taking one above turned it over: left and right
    swapped, heights upside down)."""
    below = 0.02
    h = sample @ up
    lo = float(np.percentile(h, 0.5))
    bins = np.arange(lo - 0.02, float(h.max()) + 0.02, 0.01)
    counts = np.histogram(h, bins)[0]
    for b in range(len(counts)):
        if bins[b + 1] > -below:                         # not below the camera: not the table
            break
        above = counts[b + 4: b + 8]
        if counts[b] >= min_share * len(h) and (not len(above) or counts[b] > 2.0 * above.mean()):
            centre = bins[b] + 0.005
            near = sample[np.abs(h - centre) < 2 * tol]
            mid = near.mean(0)
            n = np.linalg.eigh(np.cov((near - mid).T))[1][:, 0]
            n = n if n @ up > 0 else -n
            if n @ up < np.cos(np.radians(max_tilt_deg)):
                n = up                                    # the fit leans too far: the accelerometer's level
            n = n / np.linalg.norm(n)
            near = sample[np.abs(sample @ n - n @ mid) < tol]
            mid = near.mean(0) if len(near) > 10 else mid
            if -n @ mid > 0:
                return n, -n @ mid
            break
    return up.copy(), max(-lo, below)


def fit_table(points, tol=0.01, tries=300, seed=0, up=None, max_tilt_deg=20.0, min_share=0.03):
    """The table: (normal, d), normal . p + d the height above it, positive on the camera's side. Only level planes
    count: within max_tilt_deg of `up` (the accelerometer), or without it, facing the camera's up-down axis (the
    camera tilted at most 50 deg; a wall in front is never the table). The biggest such plane by RANSAC, refined by
    least squares; if it holds less than min_share of the points (the table seen edge-on gives almost no depth), a
    level plane through the lowest things seen (needs up). None when nothing fits."""
    if len(points) < 50:
        return None
    rng = np.random.default_rng(seed)
    sample = points[rng.choice(len(points), min(len(points), 20000), replace=False)]
    if up is not None:
        return level_table(sample, up, tol, max_tilt_deg, min_share)
    tri = sample[rng.integers(0, len(sample), (tries, 3))]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(normals, axis=1)
    ok = length > 1e-9
    normals, first = normals[ok] / length[ok, None], tri[ok, 0]
    level = np.abs(normals @ up) > np.cos(np.radians(max_tilt_deg)) if up is not None else \
        np.abs(normals[:, 1]) > np.cos(np.radians(50.0))
    normals, first = normals[level], first[level]
    best = None
    if len(normals):
        ds = -np.einsum("ij,ij->i", normals, first)
        counts = (np.abs(sample @ normals.T + ds) < tol).sum(0)
        if counts.max() >= max(100, min_share * len(sample)):
            n, d = normals[counts.argmax()], ds[counts.argmax()]
            inliers = sample[np.abs(sample @ n + d) < tol]
            centre = inliers.mean(0)
            n = np.linalg.eigh(np.cov((inliers - centre).T))[1][:, 0]     # the direction of least spread
            best = (n, -n @ centre)
    if best is None:
        if up is None:
            return None
        h0 = float(np.percentile(sample @ up, 1))          # the lowest things seen stand on the table
        best = (up.copy(), -h0)
    n, d = best
    return (n, d) if d > 0 else (-n, -d)                # the camera (the origin) on the positive side


def segments(depth_mm, standing, join_px=7, step=0.03, same_m=0.05):
    """The standing pixels split into things: cut where the depth jumps between neighbours (more than `step` of
    it: one thing in front of another), labelled, then pieces of one thing joined again (shadows, holes: within
    join_px of each other in the picture and within same_m of each other's distance). (labels, count)."""
    d = depth_mm.astype(np.float32)
    jump = np.zeros(d.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        a, b = d[: d.shape[0] - dy, : d.shape[1] - dx], d[dy:, dx:]
        cut = np.abs(a - b) > step * np.maximum(np.minimum(a, b), 1.0)
        jump[: d.shape[0] - dy, : d.shape[1] - dx] |= cut
        jump[dy:, dx:] |= cut
    count, labels = cv2.connectedComponents((standing & ~jump).astype(np.uint8), connectivity=4)
    if count <= 2:
        return labels, count
    dist = np.zeros(count)
    for i in range(1, count):
        dist[i] = np.median(d[labels == i]) / 1000.0
    parent = list(range(count))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (join_px, join_px))
    for i in range(1, count):
        near = cv2.dilate((labels == i).astype(np.uint8), kernel) > 0
        for j in np.unique(labels[near]):
            if j > i and abs(dist[i] - dist[j]) <= same_m:
                parent[root(j)] = root(i)
    roots = {r: n for n, r in enumerate(sorted({root(i) for i in range(1, count)}), start=1)}
    lut = np.zeros(count, np.int32)
    for i in range(1, count):
        lut[i] = roots[root(i)]
    out = lut[labels]
    out[~standing] = 0                                   # the jump pixels: their own neighbour's label is not known
    return out, len(roots) + 1


def region_colour(hsv, pix, s_min=0.35, v_min=0.15):
    """The colour of a region's pixels (perception/colour.py's hue vote among red, green, blue, yellow; edge pixels
    left out, they mix with what is behind): dict(colour, confidence, saturated share, votes {name: share})."""
    from perception.colour import classify as hue_vote, load_colors

    inner = cv2.erode(pix.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    pix = inner if inner.sum() >= 8 else pix
    h, sat, val = hsv[..., 0][pix], hsv[..., 1][pix], hsv[..., 2][pix]
    keep = (sat >= s_min) & (val >= v_min)
    share = float(keep.mean()) if keep.size else 0.0
    if keep.sum() < 5:
        return dict(colour=None, confidence=0.0, saturated=share, votes={})
    name, confidence, scores = hue_vote(h[keep], sat[keep], load_colors())
    total = sum(scores.values()) or 1.0
    return dict(colour=name, confidence=confidence, saturated=share,
                votes={k: v / total for k, v in scores.items()})


def detect(depth_mm, mask, rules=None, min_height=0.012, min_px=12, plane=None, join_px=7, up=None, bgr=None,
           foot_band=0.04):
    """What stands on the table inside the band (mask), measured (width as seen, height (its own bottom to top), distance,
    across) and labelled by classify() with `rules` (Rules()). Returns (objects, table plane or None, height map
    [m]); plane: the table (normal, d) to use instead of fitting one; bgr: the colour picture lined up with the
    depth (the Kinect's registered one): each region's colour is read from it and checked (Rules.colours); each
    object: dict(kind, box (x, y, w, h), pixels (bool H x W), distance, lateral, width, height [m]: its own bottom
    to its top (what the picture shows; the table level may be guessed: when the table gives no depth it is the
    lowest thing seen), top / bottom [m] above that table level, colour,
    foot: the point on the table under its lowest foot_band [m] (camera frame [m]: where it stands; the front of it,
    the Kinect sees no further))."""
    pts = pixel_points(depth_mm)
    mask = mask & (depth_mm > 0)                         # a filled hole has no point: not used here
    plane = plane if plane is not None else fit_table(pts[mask], up=up)
    if plane is None:
        return [], None, np.zeros(depth_mm.shape, np.float32)
    n, d = plane
    height = np.where(mask, pts @ n + d, 0).astype(np.float32)
    standing = mask & (height > min_height)
    standing = (cv2.morphologyEx(standing.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0) & standing
    labels, count = segments(depth_mm, standing, join_px)
    if bgr is not None:
        from perception.colour import to_hsv

        hsv = to_hsv(bgr)
    objects = []
    for i in range(1, count):
        pix = labels == i
        area = int(pix.sum())
        if area < min_px:
            continue
        ys, xs = np.nonzero(pix)
        x, y, w, h = int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        p, hts = pts[pix], height[pix]
        across = np.percentile(p[:, 0], [2, 98])          # its width as seen: across the picture [m]
        low = p[hts <= np.percentile(hts, 3) + foot_band]   # its bottom: where it stands on the table
        foot = np.median(low, axis=0)
        base_near = float(np.percentile(low[:, 2], 10))   # the front of its base (the Kinect sees no further)
        foot = foot - (foot @ n + d) * n                 # dropped onto the table plane
        objects.append(dict(kind="", box=(x, y, w, h), pixels=pix, distance=float(np.median(p[:, 2])),
                            lateral=float(np.median(p[:, 0])),
                            top=float(np.percentile(hts, 97)), bottom=float(np.percentile(hts, 3)),
                            height=float(np.percentile(hts, 97) - np.percentile(hts, 3)
                                         + min(np.percentile(hts, 3), min_height)),   # its lowest min_height: "table"
                            width=float(across[1] - across[0]), foot=foot, base_near=base_near))
        if bgr is not None:
            objects[-1]["seen_colour"] = region_colour(hsv, pix)
    return classify(objects, rules or Rules()), plane, height


class Rules:
    """The sizes that say what a region is [m] (width as seen across the picture, height: its own bottom to its top):
        smaller than block - tol (wide or high)      dropped (noise)
        block +- tol wide and high                   block
        block +- tol wide, up to `pole` high         tower (about height / block blocks)
        higher than `pole`, at most pole_width wide  pole (the H frame's)
        inside an arm's box (or a bigger arm-sized region's): at least inside_share of its box in it and within
        inside_depth [m] of its distance                      dropped: a piece of that arm, not a thing of its own
        (but a red / blue block or tower whose base is in_front nearer than the arm's base: kept, built in front)
        two of the rest arm_gap +- arm_tol apart     arms (the pair nearest arm_gap)
        anything else                                other (not shown unless asked)
    Blocks and towers must also be one of `colours` (red, blue) when a colour picture is given: at least
    min_saturated of their pixels strongly coloured and that colour winning min_vote of the hue vote (a tower may
    be red and blue); else they are 'other'."""

    def __init__(self, block=0.03, tol=0.015, pole=0.30, pole_width=0.06, arm_gap=0.50, arm_tol=0.10,
                 colours=("red", "blue"), min_saturated=0.3, min_vote=0.5, inside_share=0.6, inside_depth=0.15):
        self.block, self.tol, self.pole, self.pole_width = block, tol, pole, pole_width
        self.arm_gap, self.arm_tol = arm_gap, arm_tol
        self.inside_share, self.inside_depth = inside_share, inside_depth
        self.in_front = 0.01
        self.colours, self.min_saturated, self.min_vote = colours, min_saturated, min_vote

    def colour_of(self, o, mixed=False):
        """A block's or tower's colour if it passes (one of `colours`; a tower may be both: 'red+blue'), else None.
        Without a colour reading (no colour picture, the check off) it passes, colour unknown ('')."""
        seen = o.get("seen_colour")
        if not self.colours or seen is None:
            return ""
        if seen["colour"] is None or seen["saturated"] < self.min_saturated:
            return None                                  # grey, white, black: not a block
        votes = seen["votes"]
        ours = sum(votes.get(c, 0.0) for c in self.colours)
        if seen["colour"] in self.colours and seen["confidence"] >= self.min_vote:
            if mixed and sum(votes.get(c, 0.0) >= 0.25 for c in self.colours) > 1:
                return "+".join(c for c in self.colours if votes.get(c, 0.0) >= 0.25)
            return seen["colour"]
        if mixed and ours >= self.min_vote and sum(votes.get(c, 0.0) >= 0.25 for c in self.colours) > 1:
            return "+".join(c for c in self.colours if votes.get(c, 0.0) >= 0.25)
        return None


def box_inside(o, big):
    """How much of o's box lies in big's box (0-1)."""
    ax, ay, aw, ah = o["box"]
    bx, by, bw, bh = big["box"]
    w = min(ax + aw, bx + bw) - max(ax, bx)
    h = min(ay + ah, by + bh) - max(ay, by)
    return max(0, w) * max(0, h) / max(1, aw * ah)


def part_of(o, big, rules):
    """o is a piece of big: mostly inside its box and about as far away. A red or blue block or tower standing in
    front of big's base (nearer than its front by in_front [m]) is a thing of its own: a tower built in front of an
    arm."""
    if not (big is not o and big["box"][2] * big["box"][3] > o["box"][2] * o["box"][3]
            and box_inside(o, big) >= rules.inside_share
            and abs(o["distance"] - big["distance"]) <= rules.inside_depth):
        return False
    coloured = o["kind"] in ("block", "tower")
    in_front = o.get("base_near", o["distance"]) < big.get("base_near", big["distance"]) - rules.in_front
    return not (coloured and in_front)


def classify(objects, rules):
    """Label each measured region by its size and, blocks and towers, its colour (Rules); noise is dropped."""
    r = rules
    rest = []
    for o in objects:
        w, h = o["width"], o["height"]
        if w < r.block - r.tol or h < r.block - r.tol:
            o["kind"] = "noise"
            continue
        if abs(w - r.block) <= r.tol and abs(h - r.block) <= r.tol:
            o["kind"] = "block"
        elif abs(w - r.block) <= r.tol and h <= r.pole:
            o["kind"] = "tower"
            o["layers"] = max(2, int(round(h / r.block)))
        elif h > r.pole and w <= r.pole_width:
            o["kind"] = "pole"
            continue
        else:
            o["kind"] = "other"
            rest.append(o)
            continue
        colour = r.colour_of(o, mixed=o["kind"] == "tower")    # a block or a tower: is it red or blue?
        if colour is None:
            o["kind"], o["why"] = "other", "not " + " or ".join(r.colours)   # (block-sized: never an arm)
        else:
            o["colour"] = colour
    kept = []                                            # pieces of a bigger arm-sized region: not a second arm
    for o in sorted(rest, key=lambda o: -o["box"][2] * o["box"][3]):
        if any(part_of(o, big, r) for big in kept):
            o["kind"], o["why"] = "noise", "a piece of a bigger region"
        else:
            kept.append(o)
    rest = kept
    best = None                                          # the arms: the pair of the rest nearest arm_gap apart
    for i, a in enumerate(rest):
        for b in rest[i + 1:]:
            gap = float(np.hypot(a["lateral"] - b["lateral"], a["distance"] - b["distance"]))
            if abs(gap - r.arm_gap) <= r.arm_tol and (best is None or abs(gap - r.arm_gap) < best[0]):
                best = (abs(gap - r.arm_gap), a, b, gap)
    if best is not None:
        for o in best[1:3]:
            o["kind"], o["gap"] = "arm", best[3]
        for o in objects:                                # anything else in an arm's box at its distance: the arm
            if o["kind"] not in ("arm", "noise") and any(part_of(o, a, r) for a in best[1:3]):
                o["kind"], o["why"] = "noise", "a piece of an arm"
    return sorted((o for o in objects if o["kind"] != "noise"), key=lambda o: o["distance"])


class DepthFilter:
    """Each pixel's depth averaged over frames (weight alpha for the new one), so the noise settles. A pixel that
    jumps more than jump_mm (something moved) takes the new reading at once: no smearing. A pixel with no reading
    keeps its last one for hold frames (the Kinect drops pixels at edges now and then), then has none."""

    def __init__(self, alpha=0.3, jump_mm=40.0, hold=3):
        self.alpha, self.jump, self.hold = alpha, jump_mm, hold
        self.avg = self.missing = None

    def __call__(self, depth_mm):
        new = depth_mm.astype(np.float32)
        if self.avg is None or self.avg.shape != new.shape:
            self.avg, self.missing = new.copy(), np.zeros(new.shape, np.int16)
            return depth_mm
        got = new > 0
        had = self.avg > 0
        moved = got & (~had | (np.abs(new - self.avg) > self.jump))
        blend = got & ~moved
        self.avg[blend] += self.alpha * (new[blend] - self.avg[blend])
        self.avg[moved] = new[moved]
        self.missing[got] = 0
        self.missing[~got] += 1
        self.avg[self.missing > self.hold] = 0.0
        return self.avg.astype(np.uint16)


class PlaneFilter:
    """The table plane smoothed over frames; a big change (the camera moved) is taken at once."""

    def __init__(self, alpha=0.1, jump_m=0.05, jump_deg=5.0):
        self.alpha, self.jump_m, self.jump_cos = alpha, jump_m, np.cos(np.radians(jump_deg))
        self.plane = None

    def __call__(self, plane):
        if plane is None:
            return self.plane
        if self.plane is None or plane[0] @ self.plane[0] < self.jump_cos or abs(plane[1] - self.plane[1]) > self.jump_m:
            self.plane = plane
        else:
            n = (1 - self.alpha) * self.plane[0] + self.alpha * plane[0]
            n /= np.linalg.norm(n)
            self.plane = (n, (1 - self.alpha) * self.plane[1] + self.alpha * plane[1])
        return self.plane


class Tracker:
    """The regions followed from frame to frame, so the numbers, kinds and sizes stay put:
    a region is matched to the nearest one of the last frame (its centre within `reach_px` or half its own size,
    its distance within reach_m); it is shown once seen in `confirm` frames, and kept for `forget` frames after it
    was last seen (then dropped). Its kind is the most frequent of its last 10 frames; size and distance are
    averaged (weight alpha for the new frame). Numbers are given once and kept."""

    def __init__(self, confirm=3, forget=8, alpha=0.25, reach_px=25, reach_m=0.10, block=0.03):
        self.confirm, self.forget, self.alpha = confirm, forget, alpha
        self.reach_px, self.reach_m, self.block = reach_px, reach_m, block
        self.tracks, self.next_id = [], 1

    def __call__(self, objects):
        free = list(self.tracks)
        for o in sorted(objects, key=lambda o: -o["box"][2] * o["box"][3]):   # big ones first
            cx, cy = o["box"][0] + o["box"][2] / 2, o["box"][1] + o["box"][3] / 2
            best, best_gap = None, None
            for t in free:
                gap = np.hypot(cx - t["cx"], cy - t["cy"])
                reach = max(self.reach_px, 0.5 * max(t["box"][2], t["box"][3]))
                if gap <= reach and abs(o["distance"] - t["distance"]) <= self.reach_m and (best is None or gap < best_gap):
                    best, best_gap = t, gap
            if best is None:
                best = dict(id=None, kind=None, hits=0, kinds=[], cx=cx, cy=cy, box=o["box"], distance=o["distance"],
                            lateral=o["lateral"], foot=np.array(o["foot"], float), bottom=o["bottom"],
                            width=o["width"], height=o["height"])
                self.tracks.append(best)
            else:
                free.remove(best)
                a = self.alpha
                for key in ("distance", "width", "height", "lateral", "foot", "bottom"):
                    best[key] += a * (o[key] - best[key])
                best["cx"] += a * (cx - best["cx"])
                best["cy"] += a * (cy - best["cy"])
                best["box"] = tuple(int(round(b + a * (n - b))) for b, n in zip(best["box"], o["box"]))
            best.update(hits=best["hits"] + 1, misses=0, pixels=o["pixels"], seen=True)
            best["kinds"] = (best["kinds"] + [o["kind"]])[-15:]
            best["colours"] = (best.get("colours", []) + [o.get("colour", "")])[-15:]
        for t in free:                                   # not seen this frame
            t["misses"] = t.get("misses", 0) + 1
            t["seen"] = False
        self.tracks = [t for t in self.tracks if t["misses"] <= self.forget]
        shown = []
        for t in self.tracks:
            if t["hits"] < self.confirm:
                continue
            if t["id"] is None:
                t["id"], self.next_id = self.next_id, self.next_id + 1
            vote = max(set(t["kinds"]), key=t["kinds"].count)
            if t.get("kind") is None or t["kinds"].count(vote) >= 0.7 * len(t["kinds"]):
                t["kind"] = vote                         # a kind changes only on a clear majority
            kind = t["kind"]
            colours = [c for c, k in zip(t["colours"], t["kinds"]) if k == kind] or [""]
            o = dict(kind=kind, box=t["box"], distance=t["distance"], width=t["width"], height=t["height"],
                     lateral=t["lateral"], colour=max(set(colours), key=colours.count), foot=t["foot"].copy(),
                     bottom=t["bottom"],
                     pixels=t["pixels"] if t["seen"] else None, number=t["id"])
            if kind == "tower":
                o["layers"] = max(2, int(round(t["height"] / self.block)))
            shown.append(o)
        return sorted(shown, key=lambda o: o["number"])


STYLE = {"pole": (255, 0, 255), "arm": (255, 160, 0), "block": (0, 220, 0), "tower": (0, 0, 255),
         "other": (160, 160, 160)}


def tag(img, text, org, colour, scale=0.6, thick=1):
    """Text on a dark box, so it reads on any picture; returns its rectangle (x0, y0, x1, y1)."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0]), int(org[1])
    x = max(0, min(x, img.shape[1] - w - 4))
    y = max(h + 4, y)
    cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + base + 2), (25, 25, 25), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)
    return x - 3, y - h - 4, x + w + 3, y + base + 2


def workspace_view(view, depth_mm, mask, min_mm, objects, table="fitted", selected=None, max_mm=None, frozen=None):
    """The colour (or IR) picture and the depth picture side by side, everything outside mask black, the poles
    tinted, every region boxed and numbered; the strip below: the selected region in large (clicked: its kind,
    distance, size) and the key (blocks, towers, the frame; 'other' are only boxed, grey).
    frozen: a reading taken when it was clicked (snapshot()): shown as it was then, new detections do not change
    it. Returns (picture, hits): hits = [(x0, y0, x1, y1, number)], where a click selects that region."""
    if frozen is not None:
        selected = frozen["number"]
    colour, dview = view.copy(), depth_colour(depth_mm)
    colour[~mask] = 0
    dview[~mask] = 0
    width = colour.shape[1]
    hits = []
    chosen = None
    for number, o in enumerate(objects, start=1):
        number = o.setdefault("number", number)
        if number == selected:
            chosen = o
        style = STYLE[o["kind"]]
        if selected is not None and number != selected:
            style = tuple(int(c * 0.45) for c in style)  # the others faded while one is selected
        x, y, w, h = o["box"]
        for side, img in enumerate((colour, dview)):
            if o["kind"] == "pole" and o.get("pixels") is not None:
                img[o["pixels"]] = (0.5 * img[o["pixels"]] + 0.5 * np.array(style)).astype(np.uint8)
            cv2.rectangle(img, (x - 2, y - 2), (x + w + 1, y + h + 1), style, 2)
            r = tag(img, str(number), (x + w + 5, y + 14), style, 0.6, 2)
            off = side * width
            hits.append((x - 8 + off, y - 8, max(x + w + 8, r[2]) + off, y + h + 8, number))
    if frozen is not None:
        chosen = frozen                                  # as it was when clicked, wherever it is now
    if chosen is not None:                               # the selected one: a thick white box, its distance large
        x, y, w, h = chosen["box"]
        for img in (colour, dview):
            cv2.rectangle(img, (x - 4, y - 4), (x + w + 3, y + h + 3), (255, 255, 255), 3)
            tag(img, f"#{chosen['number']}  {chosen['distance']:.2f} m", (x - 10, y - 12), (255, 255, 255), 0.9, 2)
    out = np.hstack([colour, dview])
    kinds = [o["kind"] for o in objects]
    band = f">= {min_mm / 1000:.2f} m" + (f", <= {max_mm / 1000:.2f} m" if max_mm else "")
    label(out, [f"workspace: {band}   poles {kinds.count('pole')}   arms {kinds.count('arm')}   "
                f"blocks {kinds.count('block')}   towers {kinds.count('tower')}"
                f"   (click: distance;  m: mask, +/-: near, [/]: far cut)", f"table: {table}"])
    per_col, row_h, top = 5, 26, 78
    col_w = out.shape[1] // 3
    strip = np.zeros((top + row_h * per_col + 8, out.shape[1], 3), np.uint8)
    if chosen is not None:
        o = chosen
        name = f"tower, about {o['layers']} blocks" if o["kind"] == "tower" else o["kind"]
        name = f"{o['colour']} {name}" if o.get("colour") else name
        side = o.get("lateral", 0.0)
        where = f"{abs(side):.2f} m {'right' if side >= 0 else 'left'} of the camera's centre line"
        tag(strip, f"#{o['number']}  {name}:  {o['distance']:.2f} m away", (10, 32), STYLE[o["kind"]], 1.0, 2)
        tag(strip, f"width {100 * o['width']:.1f} cm   height {100 * o['height']:.1f} cm (its bottom "
                   f"{100 * o.get('bottom', 0.0):.1f} cm above the table level)   {where}",
            (10, 64), (230, 230, 230), 0.65, 1)
        if "taken" in o:
            tag(strip, f"reading at {o['taken']} (held: click again for a new one, right click clears)",
                (out.shape[1] - 560, 32), (255, 255, 255), 0.55, 1)
    elif selected is not None:
        tag(strip, f"#{selected} is not seen now (click another, or an empty spot to clear)", (10, 40),
            (200, 200, 200), 0.7, 1)
    else:
        tag(strip, "click a region's number (or its line below) to see its distance; right click clears", (10, 40), (200, 200, 200),
            0.7, 1)
    keyed = [o for o in objects if o["kind"] != "other"]
    rows = out.shape[0]
    for i, o in enumerate(keyed[: 3 * per_col]):
        name = f"tower ~{o['layers']}" if o["kind"] == "tower" else o["kind"]
        line = f"{o['number']:>2}  {name:9s} {o.get('colour', ''):8s} {size(o):>15s}  {o['distance']:.2f} m"
        colour_ = STYLE[o["kind"]] if selected in (None, o["number"]) else tuple(int(c * 0.45) for c in STYLE[o["kind"]])
        x0, y0, x1, y1 = tag(strip, line, (10 + col_w * (i // per_col), top + 18 + row_h * (i % per_col)), colour_)
        hits.append((x0, y0 + rows, x1, y1 + rows, o["number"]))
    if not keyed:
        tag(strip, "no blocks or towers", (10, top + 18), (200, 200, 200))
    return np.vstack([out, strip]), hits


def size(o):
    """A region's size as seen: width across the picture x height (its own bottom to top), in cm."""
    return f"{100 * o['width']:.1f} x {100 * o['height']:.1f} cm"


def label(img, lines):
    for i, text in enumerate(lines):
        org = (10, 25 + 24 * i)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


# ------------------------------------------------------------------------------------------- one frame, all steps
class Seen:
    """What one frame gave: objects (tracked; 'other' left out unless asked), every region, the kept band (mask),
    the filtered depth, the table plane and up (or None)."""

    def __init__(self, objects, regions, mask, steady, plane, up):
        self.objects, self.regions, self.mask, self.steady, self.plane, self.up = objects, regions, mask, steady, \
            plane, up

    def table_text(self):
        if self.plane is None:
            return "none found"
        if self.up is None:
            return "level by the picture (no accelerometer)"
        off = np.degrees(np.arccos(min(1.0, abs(float(self.plane[0] @ self.up)))))
        return f"level by the accelerometer ({off:.0f} deg off)"


class Pipeline:
    """The whole chain for one frame: edges cleaned, depth filtered, the band kept (min_mm .. max_mm), the table
    fitted (level by the accelerometer) and smoothed, the regions found, labelled (rules) and tracked."""

    def __init__(self, rules=None, min_mm=1200.0, max_mm=None, smooth=0.3, confirm=3, forget=8, colour=True,
                 accel=True, filtered=True, show_other=False):
        self.rules = rules or Rules()
        self.min_mm, self.max_mm, self.masking = float(min_mm), (float(max_mm) if max_mm else None), True
        self.colour, self.accel, self.filtered, self.show_other = colour, accel, filtered, show_other
        self.depth_filter, self.plane_filter = DepthFilter(alpha=smooth), PlaneFilter()
        self.tracker = Tracker(confirm, forget, alpha=smooth * 0.8, block=self.rules.block)
        self.frames = 0

    def step(self, depth, bgr=None, accel=None) -> Seen:
        self.frames += 1
        up = camera_up(accel) if self.accel else None
        steady = clean_edges(depth)
        if self.filtered:
            steady = self.depth_filter(steady)
        mask = far_mask(steady, self.min_mm, self.max_mm) if self.masking else steady > 0
        plane = fit_table(pixel_points(steady)[mask & (steady > 0)], up=up, seed=self.frames)
        if self.filtered:
            plane = self.plane_filter(plane)
        regions, _, _ = detect(steady, mask, self.rules, plane=plane, bgr=bgr if self.colour else None)
        objects = self.tracker(regions) if self.filtered else regions
        if not self.show_other:
            objects = [o for o in objects if o["kind"] != "other"]
        return Seen(objects, regions, mask, steady, plane, up)


# ------------------------------------------------------------------------------------------- the other team's frame
def level_of(plane, up):
    """The table's normal turned to point up (the accelerometer's side), or up when there is no plane."""
    if plane is None:
        return up
    n = np.asarray(plane[0], float)
    return -n if up is not None and n @ np.asarray(up, float) < 0 else n


def flat(v, up):
    """v with its part along up taken out, made unit length (None when nothing is left)."""
    v = np.asarray(v, float) - (np.asarray(v, float) @ up) * up
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else None


class OpponentLock:
    """The other team's two arms' bases, taken while they are seen as a pair (Rules: about arm_gap apart) and
    averaged over `frames` frames, then held (their arms move in the match; the bases do not). behind [m]: how far
    the pan axis is behind the front of the arm the Kinect sees.

    Their origin is the middle of the two bases; their forward line is square to the line between them. Our
    TABLE frame: x forward (from us towards them: away from the Kinect), y left (towards follower_pink), z up; their
    origin is at origin_xy in it (measured: 0.80 m straight ahead when the tables are in line)."""

    def __init__(self, frames=30, behind=0.04):
        self.frames, self.behind = int(frames), float(behind)
        self.samples, self.bases, self.up = [], None, None

    @property
    def locked(self):
        return self.bases is not None

    def reset(self):
        self.samples, self.bases = [], None

    def add(self, objects, up):
        """One frame's objects; True once locked."""
        if self.locked:
            return True
        if up is None:
            up = np.array([0.0, -1.0, 0.0])
        arms = [o for o in objects if o["kind"] == "arm"]
        if len(arms) != 2:
            return False
        feet = []
        for o in sorted(arms, key=lambda o: o["lateral"]):       # left to right in the picture: the same order
            foot = np.asarray(o["foot"], float)
            sight = flat(foot, up)                                # the Kinect sees its front: the axis is behind
            feet.append(foot + self.behind * sight if sight is not None else foot)
        self.samples.append(feet)
        self.up = up if self.up is None else self.up
        if len(self.samples) >= self.frames:
            arr = np.array(self.samples)
            self.bases = np.median(arr, axis=0)
            self.up = up
        return self.locked

    def progress(self):
        return len(self.samples), self.frames

    def axes(self):
        """(their origin, our x, our y) in the camera frame; None until locked."""
        if not self.locked:
            return None
        a, b = self.bases
        up = self.up
        origin = (a + b) / 2.0
        line = flat(b - a, up)
        forward = flat(np.cross(up, line), up)                   # square to the arms' line, along the table
        if forward @ origin < 0:                                 # ours points away from the Kinect (towards them)
            forward = -forward
        left = np.cross(up, forward)                             # camera frame is right-handed: z up x x = left
        return origin, forward, left

    def gap(self):
        return float(np.linalg.norm(self.bases[1] - self.bases[0])) if self.locked else None

    def offset(self, point):
        """point (camera frame) from their origin in our axes: (forward, left) [m]."""
        origin, forward, left = self.axes()
        v = np.asarray(point, float) - origin
        return float(v @ forward), float(v @ left)

    def to_table(self, point, origin_xy=(0.80, 0.0)):
        """point (camera frame) in our TABLE frame [m] (x, y)."""
        fx, ly = self.offset(point)
        return float(origin_xy[0] + fx), float(origin_xy[1] + ly)

    def table_dir(self, v, plane):
        """A direction (camera frame) in our TABLE frame (x, y, z): forward, left, up."""
        _, forward, left = self.axes()
        v = np.asarray(v, float)
        return [float(v @ forward), float(v @ left), float(v @ plane[0])]

    def to_table3(self, point, origin_xy, plane):
        """point (camera frame) in our TABLE frame [m] (x, y, z): z its height above the table plane."""
        x, y = self.to_table(point, origin_xy)
        n, d = plane
        return x, y, float(np.asarray(point, float) @ n + d)


class KinectAt:
    """The Kinect where it is set up (thrower.kinect.position, yaw_deg: our TABLE frame), to place what it sees
    without the other team's arms: forward is its view made level (up from the accelerometer / the table plane), left
    is up x forward; its camera over xy, turned yaw_deg from our x (0 = looking straight ahead, at them)."""

    def __init__(self, xy=(0.0, 0.0), yaw_deg=0.0):
        self.xy, self.yaw = (float(xy[0]), float(xy[1])), math.radians(float(yaw_deg))

    def to_table(self, point, up):
        up = np.asarray(up if up is not None else [0.0, -1.0, 0.0], float)
        forward = flat([0.0, 0.0, 1.0], up)
        left = np.cross(up, forward)
        f, lft = float(np.asarray(point, float) @ forward), float(np.asarray(point, float) @ left)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.xy[0] + c * f - s * lft, self.xy[1] + s * f + c * lft


def placer(frame, lock, origin_xy, at, up):
    """point (camera frame) -> our TABLE (x, y): through their arms (frame 'arms', once locked) or the Kinect's own
    set-up position (frame 'fixed'); None when it cannot yet (arms, not locked)."""
    if frame == "fixed":
        return lambda point: at.to_table(point, up)
    if lock.locked:
        return lambda point: lock.to_table(point, origin_xy)
    return None


def target_point(o, rules, up=None):
    """Where a tower (or block) stands: its foot, pushed back half a block along the line of sight, level with the
    table (the Kinect sees its front face)."""
    foot = np.asarray(o["foot"], float)
    sight = flat(foot, up if up is not None else np.array([0.0, -1.0, 0.0]))
    return foot + 0.5 * rules.block * sight if sight is not None else foot


def aim_text(lock, found, origin_xy, rules, up, frame="arms", at=None):
    """One line: how what is seen is placed, their bases, and the target (in our TABLE frame)."""
    arms = (f"their bases {100 * lock.gap():.1f} cm apart" if lock.locked else
            "locking the other team's arms: {}/{} frames with both seen".format(*lock.progress()))
    if frame == "fixed":
        line = f"Kinect at our ({at.xy[0]:.2f}, {at.xy[1]:.2f}), {math.degrees(at.yaw):+.0f} deg; {arms}"
    else:
        if not lock.locked:
            return arms
        line = f"{arms}; their origin = our ({origin_xy[0]:.2f}, {origin_xy[1]:.2f})"
    if found is None:
        return line + "   no tower seen"
    (x, y), o = found
    dx, dy = x - origin_xy[0], y - origin_xy[1]
    return line + (f"   TARGET #{o.get('number', '?')}: our TABLE ({x:.3f}, {y:.3f}) = {100 * abs(dx):.1f} cm "
                   f"{'towards us' if dx < 0 else 'beyond'}, {100 * abs(dy):.1f} cm {'left' if dy >= 0 else 'right'} "
                   f"of their origin")


def choose_target(objects, place, origin_xy, rules, up=None, kinds=("tower",)):
    """Of `kinds`, the one nearest their origin: ((x, y) our TABLE, the object), or None. place: point -> (x, y)
    (placer()), or an OpponentLock (through their arms)."""
    if hasattr(place, "to_table"):
        lock = place
        place = lambda point: lock.to_table(point, origin_xy)          # noqa: E731
    best = None
    for o in objects:
        if o["kind"] not in kinds:
            continue
        xy = place(target_point(o, rules, up))
        d = np.hypot(xy[0] - origin_xy[0], xy[1] - origin_xy[1])
        if best is None or d < best[0]:
            best = (d, xy, o)
    return None if best is None else (best[1], best[2])


def opponent_event(lock, objects, origin_xy, rules, up, plane, target=None, frame="arms", at=None):
    """What the Kinect predicts, in our TABLE frame, for the live PyBullet view (monitor/pybullet_view.py, the
    'opponent' event): the Kinect where it is set up (at), their two bases and origin (set, and seen), each tower,
    block and pole with its height and colour, the target marked. frame: how what is seen is placed (placer()); with
    'arms', where their arms would put the Kinect (a check on that chain: it should be where it is set up)."""
    at = at or KinectAt()
    level = level_of(plane, up)
    got, need = lock.progress()
    m = {"locked": lock.locked, "progress": [got, need], "origin": [float(v) for v in origin_xy], "frame": frame,
         "kinect": [at.xy[0], at.xy[1], math.degrees(at.yaw)], "block": float(rules.block), "things": [],
         "target": None}
    place = placer(frame, lock, origin_xy, at, level)
    if lock.locked and place is not None:
        m["bases"] = [list(place(b)) for b in lock.bases]
        m["gap"] = lock.gap()
        m["origin_seen"] = list(np.mean(m["bases"], axis=0))
        if frame == "arms":
            m["kinect_from_arms"] = list(lock.to_table(np.zeros(3), origin_xy))
    if place is None:
        return m
    for o in objects:
        if o["kind"] not in ("tower", "block", "pole"):
            continue
        where = target_point(o, rules, level) if o["kind"] != "pole" else np.asarray(o["foot"], float)
        x, y = place(where)
        thing = {"kind": o["kind"], "x": x, "y": y, "height": float(o["height"]), "width": float(o["width"]),
                 "colour": o.get("colour") or "", "layers": int(o.get("layers", 1)), "number": o.get("number")}
        m["things"].append(thing)
        if target is not None and o is target[1]:
            m["target"] = thing
    return m


def publish_opponent(*args, **kw):
    """opponent_event(...) published on core/telemetry.py (a no-op when no view listens)."""
    from core import telemetry

    if telemetry.active():
        telemetry.publish("opponent", **opponent_event(*args, **kw))


# ------------------------------------------------------------------------------------------- in a thread, for a game
class KinectWatch:
    """The Kinect read in a thread of its own: each frame through the Pipeline, the other team's bases locked first,
    then their tower followed and put in our TABLE frame. .target() gives it to the thrower; .picture() the window.

    settings: the thrower's kinect section (config/games/final.yaml thrower.kinect): opponent_origin, min_depth,
    max_depth, the size rules, lock_frames, arm_behind, target_kinds, steady_frames, max_jump."""

    def __init__(self, kinect, k, block=0.03, log=print):
        self.kinect, self.k, self.log = kinect, k, log
        self.rules = Rules(block, float(k["tol"]), float(k["pole"]), float(k["pole_width"]), float(k["arm_gap"]),
                           float(k["arm_tol"]), tuple(k["colours"]), float(k["min_saturated"]))
        self.pipe = Pipeline(self.rules, 1000.0 * float(k["min_depth"]),
                             1000.0 * float(k["max_depth"]) if k.get("max_depth") else None,
                             float(k["smooth"]), colour=bool(k["colour"]))
        self.lock = OpponentLock(int(k["lock_frames"]), float(k["arm_behind"]))
        self.origin_xy = tuple(float(v) for v in k["opponent_origin"])
        self.frame = str(k.get("frame", "arms"))
        self.at = KinectAt(k.get("position", (0.0, 0.0)), k.get("yaw_deg", 0.0))
        self.cond = threading.Condition()
        self.history = []                             # (time, xy, tower) of the target, the last frames
        self._picture = None
        self.frames = 0
        self.stop_event = threading.Event()
        self.thread = None

    # the thread
    def start(self):
        self.thread = threading.Thread(target=self._run, name="kinect", daemon=True)
        self.thread.start()
        return self

    def _run(self):
        while not self.stop_event.is_set():
            try:
                rgb, depth = self.kinect.video(), self.kinect.depth()
                if rgb is None or depth is None:
                    continue
                _, accel = self.kinect.state()
                self.update(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), depth, accel)
            except Exception as error:                # noqa: BLE001 - the thrower then sees no target
                self.log(f"  kinect: {error}")
                time.sleep(0.5)

    def update(self, bgr, depth, accel):
        """One frame (also called directly by tests)."""
        seen = self.pipe.step(depth, bgr, accel)
        self.frames += 1
        if not self.lock.locked and self.lock.add(seen.objects, seen.up):
            self.log(f"  kinect: the other team's bases locked: {100 * self.lock.gap():.1f} cm apart "
                     f"(expected {100 * self.rules.arm_gap:.0f} +- {100 * self.rules.arm_tol:.0f})")
        level = level_of(seen.plane, seen.up)
        place = placer(self.frame, self.lock, self.origin_xy, self.at, level)
        found = None if place is None else choose_target(seen.objects, place, self.origin_xy, self.rules, level,
                                                         tuple(self.k["target_kinds"]))
        now = time.monotonic()
        if now - getattr(self, "_published", 0.0) > 0.25:  # the live PyBullet view: what is predicted, 4 a second
            self._published = now
            publish_opponent(self.lock, seen.objects, self.origin_xy, self.rules, seen.up, seen.plane, found,
                             frame=self.frame, at=self.at)
        with self.cond:
            if found is not None:
                self.history.append((time.monotonic(), found[0], found[1]))
                self.history = self.history[-int(self.k["steady_frames"]) * 3:]
            self._picture = self.draw(bgr, seen, found)
            self.cond.notify_all()
        return found

    def choose(self, objects, up=None):
        """The tower to aim at: of target_kinds, the one nearest their origin: ((x, y) TABLE, the object)."""
        place = placer(self.frame, self.lock, self.origin_xy, self.at, up)
        return None if place is None else choose_target(objects, place, self.origin_xy, self.rules, up,
                                                        tuple(self.k["target_kinds"]))

    def target(self, timeout=10.0):
        """The tower in our TABLE frame (x, y) [m], held steady: the median of the last steady_frames readings when
        they agree within max_jump [m]; None when none within timeout [s] (or not locked)."""
        n, jump = int(self.k["steady_frames"]), float(self.k["max_jump"])
        end = time.monotonic() + timeout
        with self.cond:
            while not self.stop_event.is_set():
                now = time.monotonic()
                fresh = [xy for t, xy, _ in self.history if now - t < 2.0]
                if len(fresh) >= n:
                    last = np.array(fresh[-n:])
                    mid = np.median(last, axis=0)
                    if np.max(np.linalg.norm(last - mid, axis=1)) <= jump:
                        return float(mid[0]), float(mid[1])
                left = end - now
                if left <= 0:
                    return None
                self.cond.wait(min(left, 0.5))
        return None

    def picture(self):
        with self.cond:
            return None if self._picture is None else self._picture.copy()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    # the window
    def draw(self, bgr, seen, found):
        img, _ = workspace_view(bgr, seen.steady, seen.mask, self.pipe.min_mm, seen.objects, seen.table_text(),
                                max_mm=self.pipe.max_mm)
        line = aim_text(self.lock, found, self.origin_xy, self.rules, seen.up, self.frame, self.at)
        strip = np.zeros((30, img.shape[1], 3), np.uint8)            # the aim in a strip of its own, below
        tag(strip, line, (8, 21), (255, 255, 255), 0.5, 1)
        return np.vstack([img, strip])
