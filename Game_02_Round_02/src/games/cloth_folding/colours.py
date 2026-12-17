"""Measure the four cloths' colours for config colours.known (python run_game.py cloth_folding colours [--save]).

Lay the four cloths flat on the table, apart or side by side, out from under the arms, with no one leaning over the
table (a shadow or a hand changes the colour). The cloths are found as before (colours learnt from each picture,
colours.use off for this), each cloth's colour is the MEDIAN of its pixels' a*, b* relative to the table's (a shadow
or a glare patch does not pull it, as it would a mean), over a few pictures. Each is named after the known colour
nearest its hue (each name once); the old and new values are printed, and --save writes the new ones into
config/games/cloth_folding.yaml, changing only those lines (the rest of the file as it is). A saved frame (.npz or
picture) can be measured instead of the camera (--frame).
"""
from __future__ import annotations

import math
import re

import numpy as np

from core.paths import GAMES_CONFIG

CONFIG = GAMES_CONFIG / "cloth_folding.yaml"


def measure(result):
    """[(centre TABLE xy, (a*, b*) relative to the table, pixels)] of each cloth in a perception result: the median
    of its pixels' colour in the top view."""
    import cv2

    lab = cv2.cvtColor(result.top, cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128.0 - result.table_ab[0], lab[..., 2] - 128.0 - result.table_ab[1]
    out = []
    view = result.view
    for c in result.cloths:
        m = c.mask
        if m is None or m.sum() < 500:
            continue
        if view is not None:                     # the arms (at home, over the tape's near edge) are no cloth: only
            rows, cols = np.nonzero(m)           # the pixels beyond it count, and a region needs half a cloth there
            xy = view.mm_to_table(view.to_mm(np.column_stack([cols, rows])))
            keep = xy[:, 0] >= ARMS_BEFORE_X
            m = np.zeros_like(m)
            m[rows[keep], cols[keep]] = True
            if m.sum() < MIN_CLOTH_PART * 90000.0 * view.ppm ** 2:
                continue
        out.append((np.asarray(c.corners_table, float).mean(axis=0), (float(np.median(a[m])), float(np.median(b[m]))),
                    int(m.sum())))
    return out


def hue(ab):
    return math.degrees(math.atan2(ab[1], ab[0])) % 360.0


def name_them(found, known):
    """{name: (a*, b*)}: each found cloth named after the known colour nearest its hue, each name once (the
    closest pairs first)."""
    pairs = sorted(((abs((hue(f[1]) - hue(k) + 180.0) % 360.0 - 180.0), i, n)
                    for i, f in enumerate(found) for n, k in known.items()), key=lambda t: t[0])
    named, used = {}, set()
    for err, i, n in pairs:
        if i in used or n in named:
            continue
        named[n] = (found[i][1], err)
        used.add(i)
    return named


ARMS_BEFORE_X = 0.08  # [m] TABLE x: nearer the arms than this (their home poses over the tape's near edge) is left out
MIN_CLOTH_PART = 0.5  # a region needs this part of a 300 x 300 cloth's area beyond that
MIN_CHROMA = 15.0   # a cloth this grey (chroma, a*b* vs the table) is no cloth: the table, a shadow


def save(named, path=CONFIG):
    """Replace the known colours' lines under colours.known in the config, keeping every other line as it is."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    in_colours = in_known = False
    done = set()
    for i, line in enumerate(lines):
        if re.match(r"^\S", line):
            in_colours, in_known = line.startswith("colours:"), False
            continue
        if in_colours and re.match(r"^  known:", line):
            in_known = True
            continue
        if in_known and re.match(r"^  \S", line):
            in_known = False
        if in_known:
            m = re.match(r"^(\s+)([^:#]+):\s*\[[^\]]*\](.*)$", line.rstrip("\n"))
            if m and m.group(2).strip() in named:
                n = m.group(2).strip()
                (a, b), _ = named[n]
                comment = re.sub(r"#\s*\d+ deg\)?", f"# {hue((a, b)):.0f} deg", m.group(3)) if m.group(3) else ""
                lines[i] = f"{m.group(1)}{n}: [{a:.1f}, {b:.1f}]{comment}\n"
                done.add(n)
    path.write_text("".join(lines), encoding="utf-8")
    return done


def arms_side(view, shape):
    """The picture's pixels nearer the arms than ARMS_BEFORE_X (TABLE x): where they stand at home, left out (no arm
    joints here to draw them from, as the round does)."""
    if view is None:
        return None
    h, w = shape[:2]
    v, u = np.mgrid[0:h, 0:w]
    xy = view.mm_to_table(view.image_to_mm(np.column_stack([u.ravel(), v.ravel()])))
    return (xy[:, 0] < ARMS_BEFORE_X).reshape(h, w)


def show_picture(image, result, show):
    """What was seen: the camera picture and the top view with each region found (outputs/cloth_folding/colours.png);
    show: also in a window (any key closes it)."""
    import cv2

    from core.paths import OUTPUTS
    from games.cloth_folding.view import draw_image, draw_top

    a, b = draw_image(image, result), draw_top(result)
    b = cv2.resize(b, (int(b.shape[1] * a.shape[0] / b.shape[0]), a.shape[0]))
    both = np.hstack([a, b])
    path = OUTPUTS / "cloth_folding" / "colours.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), both)
    print(f"what was seen (last picture): {path}")
    if show:
        cv2.imshow("colours: what was seen (any key = close)", both)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main(args, s):
    from games.cloth_folding import analyse

    s = {**s, "colours": {**s["colours"], "use": False},       # find the cloths as before: colours learnt
         "shapes": {**s["shapes"], "min_inside": 0.0}}          # ... anywhere in view, also outside the tape (the
    #                                                             rules' outer cloths lie mostly outside it)
    known = {n: tuple(map(float, v)) for n, v in (s["colours"].get("known") or {}).items()}
    if not known:
        raise SystemExit("config colours.known is empty: nothing to name the cloths after")
    results = []
    if args.frame:
        from perception.cloth.camera import load_frame

        image, cloud = load_frame(args.frame)
        view = analyse(image, cloud, s).view
        mask = arms_side(view, image.shape)
        results.append(analyse(image, cloud, s, view=view, find=False, exclude=mask))
        last_image = image
    else:
        from games.cloth_folding.run_views import calibrated_view_for
        from perception.cloth.camera import Zed

        zed = Zed(args)
        try:
            view, mask = calibrated_view_for(s, zed), None
            for _ in range(int(args.pictures)):
                image, cloud = zed.grab(depth=False)
                if image is not None:
                    if view is None:
                        view = analyse(image, None, s).view
                    if mask is None and view is not None:
                        mask = arms_side(view, image.shape)
                    results.append(analyse(image, None, s, view=view, find=view is None, exclude=mask))
                    last_image = image
        finally:
            zed.close()
    per = {}                                                    # by position, over the pictures
    for r in results:
        for xy, ab, n in measure(r):
            key = min(per, key=lambda k: float(np.linalg.norm(np.array(k) - xy)), default=None)
            if key is None or float(np.linalg.norm(np.array(key) - xy)) > 0.08:
                key = (float(xy[0]), float(xy[1]))
                per[key] = []
            per[key].append(ab)
    found = [(np.array(k), (float(np.median([v[0] for v in abs_])), float(np.median([v[1] for v in abs_]))), len(abs_))
             for k, abs_ in per.items() if len(abs_) >= max(1, len(results) // 2)]
    found.sort(key=lambda f: f[0][1])
    print(f"{len(found)} cloth(s) seen in {len(results)} picture(s) (blue side first):")
    for xy, ab, _ in found:
        print(f"  at ({xy[0]:.2f}, {xy[1]:+.2f}): a*b* vs table ({ab[0]:+.1f}, {ab[1]:+.1f}), hue {hue(ab):.0f} deg, "
              f"chroma {math.hypot(*ab):.0f}")
    grey = [f for f in found if math.hypot(*f[1]) < MIN_CHROMA]
    for xy, ab, _ in grey:
        print(f"  ({xy[0]:.2f}, {xy[1]:+.2f}) left out: chroma {math.hypot(*ab):.0f} < {MIN_CHROMA:.0f}, nearly the "
              f"table's own colour (a shadow, a mark, not a cloth)")
    found = [f for f in found if math.hypot(*f[1]) >= MIN_CHROMA]
    named = name_them(found, known)
    print("\nnamed after the nearest known hue (old -> new):")
    for n, old in known.items():
        if n in named:
            (a, b), err = named[n]
            warn = "   <- far from the old hue: check it is this cloth" if err > 30 else ""
            print(f"  {n:13s} [{old[0]:+.1f}, {old[1]:+.1f}] hue {hue(old):.0f}  ->  [{a:+.1f}, {b:+.1f}] hue "
                  f"{hue((a, b)):.0f}{warn}")
        else:
            print(f"  {n:13s} [{old[0]:+.1f}, {old[1]:+.1f}]  (not seen: kept)")
    hues = sorted(hue(v[0]) for v in named.values())
    gaps = [(hues[(i + 1) % len(hues)] - hues[i]) % 360 for i in range(len(hues))] if len(hues) > 1 else []
    if gaps and min(gaps) < 2 * float(s["colours"].get("max_hue_error", 40.0)) * 0.6:
        print(f"\nnote: two cloths' hues are only {min(gaps):.0f} deg apart: they may be confused")
    if results:                                  # the picture: what the round will see with these colours
        new = {**known, **{n: v[0] for n, v in named.items()}}
        s_known = {**s, "colours": {**s["colours"], "use": True, "known": {n: list(v) for n, v in new.items()},
                                    "ignore_inside": True}}
        seen = analyse(last_image, None, s_known, view=results[-1].view, find=False, exclude=mask)
        show_picture(last_image, seen, getattr(args, "show", False))
    if args.save and len(named) < len(known):
        print(f"\nNOT saved: {len(named)} of the {len(known)} cloths seen. Lay all {len(known)} flat on the table, "
              f"apart, in the camera's view, the arms at home, and run it again")
    elif args.save:
        done = save(named)
        print(f"\nsaved {', '.join(sorted(done))} into {CONFIG}")
    else:
        print("\n(not saved: add --save to write them into the config)")
