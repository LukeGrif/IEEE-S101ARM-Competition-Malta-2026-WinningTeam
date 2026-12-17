"""The tower's height from the camera's picture (tower_height_from_image), for run.py.

The ZED's depth does not see the tower: from above, a tower beside the point under the camera is drawn out into a
streak pointing away from that point, and its edges run along the stereo baseline, so the plain red / blue faces on
the white table give the matching nothing and the depth fills them in with the table; from ~7 blocks up the top is
also nearer than the ZED's minimum range. The image does see it: the higher the top, the further out the streak
reaches, and the far end's ray meets the vertical line over the tower's far edge at the top's height; the streak's
near end gives the base. On our recording of 1 to 12 blocks every height came out 2-8 mm under the real one (median
5 mm: config/tower.yaml verify.image_height_bias), and all 12 were counted right.

perception/colour.py is Game 1's (../Game_01_Round_01_02_03/src, put on the path by run.py).
"""
from __future__ import annotations

import numpy as np


def tower_height_from_image(frame, cam, centre, size, colours, settings=None):
    """The tower's height [m] from the left image alone. frame: BGR picture; cam: perception's Camera (its frame is
    the one `centre` is in, the table at z = 0); centre: where the tower should stand (x, y); colours: {name: {hue,
    sigma}} of the block colours (perception/colour.py).
    The block-coloured piece nearest that spot in the picture is the tower's foot; the line from the point under the
    camera through it is the streak's line; its pieces along that line are joined while each starts within 1.5 blocks
    over the last one's top (a block of another colour leaves a gap). The streak's near end, cast onto the table, is
    the foot's edge facing the camera (so the base is measured, not assumed); the far end's ray meets the vertical
    line over the top's far edge (one block further from the camera) at the top's height; plus
    verify.image_height_bias. Returns {height, base_xy, top_out_of_view, far_px} or None when no block colour is seen
    within 2.5 blocks of the spot."""
    import cv2

    from perception.colour import hue_dist, to_hsv

    v = {"image_height_bias": 0.005, "image_min_saturation": 0.35, "image_min_value": 0.12, "image_sigmas": 2.5}
    v.update(settings or {})
    fx, fy, cx, cy = cam.K
    pos = np.asarray(cam.pos, float)
    centre = np.asarray(centre, float)[:2]
    nadir = cam.project(np.array([pos[0], pos[1], 0.0]))[0]
    spot = cam.project(np.array([centre[0], centre[1], 0.0]))[0]
    if np.linalg.norm(spot - nadir) < 5.0:
        return None                                       # right under the camera: no streak to measure
    away = (centre - pos[:2]) / max(np.linalg.norm(centre - pos[:2]), 1e-9)
    width_px = np.linalg.norm(cam.project(np.array([*(centre + size * np.array([-away[1], away[0]])), 0.0]))[0] - spot)

    def ray(px):
        d = cam.R.T @ np.array([(px[0] - cx) / fx, (px[1] - cy) / fy, 1.0])
        return d / np.linalg.norm(d)

    hsv = to_hsv(frame)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = np.zeros(hue.shape, bool)
    for c in colours.values():
        mask |= hue_dist(hue, c["hue"]) < float(v["image_sigmas"]) * float(c["sigma"])
    mask &= (sat > float(v["image_min_saturation"])) & (val > float(v["image_min_value"]))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
    pieces = {}
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= 30:
            ys, xs = np.nonzero(labels == i)
            pieces[i] = np.column_stack([xs, ys]).astype(float)
    near_spot = {i: float(np.min(np.linalg.norm(pts - spot, axis=1))) for i, pts in pieces.items()}
    near_spot = {i: d for i, d in near_spot.items() if d < 2.5 * width_px}
    if not near_spot:
        return None
    foot = min(near_spot, key=near_spot.get)
    r_dir = pieces[foot].mean(axis=0) - nadir
    r_dir /= np.linalg.norm(r_dir)
    normal = np.array([-r_dir[1], r_dir[0]])
    along = {i: (pts - nadir) @ r_dir for i, pts in pieces.items()}
    a_near = float(np.quantile(along[foot], 0.01))
    d0 = ray(nadir + r_dir * a_near)
    near_edge = pos + d0 * (-pos[2] / d0[2])             # the foot's edge facing the camera, on the table
    reach = float(np.linalg.norm(near_edge[:2] - pos[:2]))
    base_xy = near_edge[:2] + (near_edge[:2] - pos[:2]) / max(reach, 1e-9) * size / 2.0
    far_edge = reach + size                              # the top's far edge, horizontally from the camera

    def height_at(a):
        d = ray(nadir + r_dir * a)
        return float(pos[2] + far_edge / max(np.hypot(d[0], d[1]), 1e-9) * d[2])

    corridor = max(20.0, 1.2 * width_px)
    top_a = float(np.quantile(along[foot], 0.995))
    top = height_at(top_a)
    others = sorted((float(np.quantile(along[i], 0.01)), float(np.quantile(along[i], 0.995))) for i in pieces
                    if i != foot and abs((cents[i] - nadir) @ normal) <= corridor)
    join_limit = v.get("image_join_max_height", float("inf"))
    for a0, a1 in others:
        if a0 <= a_near or a1 <= top_a or height_at(a0) > top + 1.5 * size:
            continue
        candidate_top = height_at(a1)
        if candidate_top + float(v["image_height_bias"]) <= join_limit:
            top_a, top = a1, max(top, candidate_top)
    far = nadir + r_dir * top_a
    h, w = frame.shape[:2]
    out = not (3 <= far[0] <= w - 4 and 3 <= far[1] <= h - 4)
    return {"height": top + float(v["image_height_bias"]), "base_xy": base_xy, "top_out_of_view": out,
            "far_px": far}
