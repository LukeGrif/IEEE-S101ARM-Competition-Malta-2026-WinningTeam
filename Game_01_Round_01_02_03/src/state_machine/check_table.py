"""Pick and place, the simple behaviour tree, step 1: check the table (before any arm moves).

    → check the table
    ├─ ↻ until something is found         looks again and again (never gives up; bb["stop"] ends it)
    │    └─ → look
    │         ├─ detect objects           at least one object
    │         └─ detect bins              at least one bin
    └─ make each arm's list
         for each object: which arm reaches the object AND its bin, and which arms get near it?
           only this arm gets near it (no other arm within --max-reach + --shared-margin) and it reaches its bin
               → that arm's list (it never meets the other arm there)
           both arms get near it, and one of them (or both) can take it to its bin:
               centre_width (the simple tree: 7 cm): a strip that wide down the middle, between the two arms'
               bases; an object on one arm's side of it goes to THAT arm's list (when that arm reaches it and its
               bin; the area both arms reach stays one arm at a time); in the strip, or that arm cannot take it
               → the both list
           one arm reaches the object, the other its bin → the handoff list
         each list: the most points first (the rules' points, `points`), then in an arm's list the tallest
         object first, of the same height the nearest row (TABLE x) first; the both / handoff lists nearest first
         room_first (config/games/pick_and_place_simple.yaml): an arm's list takes a pile apart from its OUTSIDE:
         before the points, the objects whose two fingers have room to come down (planning/footprints.py
         peel_order) first, and each one taken makes room for the ones behind it (item["turn"])

    bb = check_the_table(look, bases, max_reach, bin_colour, missed=[...], previous=[...])
    bb["lists"]     {arm: [item, ...]}   item: {"object", "bin", "arm", "distance"} (object -> arm base [m])
    bb["both"]      [item, ...]          both arms reach the object and its bin ("arm": None, "bins": {arm: bin})
    bb["handoff"]   [item, ...]          one arm reaches the object, the other its bin ("arm": None, no owner yet)
    bb["left"]      [(object, why), ...] no rule for it, no bin of its colour, or no arm reaches it
    Each list's order: the objects that were already on the table at the last check first, then the ones missed last
    time, then the NEW ones (not seen at the last check); within each group the most points first (points(object):
the rules' points, games/rules.py; None: not used), then as said above.
    missed: objects a grasp missed in the last pick and place (step 2): seen again (same shape, within MISSED_RADIUS
    of where they were), they go after the other known objects (item["missed"]: True), every time.
    previous: the objects seen at the last check; an object of the same shape within KNOWN_RADIUS of one of them is
    known, any other is new (item["new"]: True). None (the first check): none is new.

look() -> (objects, bins): one look at the table, as games/pick_and_place.py detect() gives them (dicts with name,
colour, xyz in the TABLE frame; a bin's yaw, when known, sets its drop point: state_machine/coordinator.py
box_reach). bases: {arm: (x, y)} in the TABLE frame. bin_colour(object) -> the colour of its bin, or None.
Nothing here moves an arm. Run it: python run_game.py pick_and_place_simple (games/pick_and_place_simple.py).
"""
from __future__ import annotations

import numpy as np

from state_machine.behaviour import Action, RepeatUntilSuccess, Sequence
from state_machine.coordinator import Regions, bin_in_reach, box_reach, reach

MISSED_RADIUS = 0.10     # a missed object seen this close to where it was is that object (the jaws may push it) [m]
KNOWN_RADIUS = 0.05      # an object seen this close to one of the last check (same shape) is that one, not new [m]
HEIGHT_STEP = 0.01       # heights are compared in steps this big (the camera's height of an object jitters) [m]
STILL_THERE = 0.03       # an object "placed" but seen this close to where it was picked was never picked [m]


def missed_counts(objects, missed) -> dict:
    """The detections that are objects missed last time: for each missed one, the NEAREST detection of the same
    shape (not the colour: the camera's colour of an object can change from one look to the next) within
    MISSED_RADIUS of where it was (only that one: a neighbour of the same shape is not made missed too); for each
    "placed" one (how: "placed") the nearest still within STILL_THERE of where it was picked (the grasp felt it but did
    not take it). Returns {id(): how many times it was missed so far} (a miss: m["misses"], default 1)."""
    found = {}
    for m in missed:
        radius = STILL_THERE if m.get("how") == "placed" else MISSED_RADIUS
        near = [o for o in objects if o.get("name") == m.get("name") and id(o) not in found
                and reach(o["xyz"], m["xyz"][:2]) <= radius]
        if near:
            found[id(min(near, key=lambda o: reach(o["xyz"], m["xyz"][:2])))] = int(m.get("misses", 1))
    return found


def recheck(objects, missed, misses_before_last=1) -> list[str]:
    """What became of each object missed (or placed) last time, as lines for the terminal."""
    lines = []
    for m in missed:
        n = int(m.get("misses", 1))
        where = ("after the known ones in its list" if n >= misses_before_last else
                 f"tried again where it is in its list (miss {n} of {misses_before_last})")
        radius = STILL_THERE if m.get("how") == "placed" else MISSED_RADIUS
        near = [o for o in objects if o.get("name") == m.get("name") and reach(o["xyz"], m["xyz"][:2]) <= radius]
        what = f"{m.get('colour') or '?'} {m.get('name')} (x {m['xyz'][0]:.2f} y {m['xyz'][1]:.2f})"
        if m.get("how") == "placed":
            if near:
                lines.append(f"placed last time but still on the table: {what}: counted as a miss, {where}")
        elif near:
            o = min(near, key=lambda o: reach(o["xyz"], m["xyz"][:2]))
            lines.append(f"missed last time: {what}: seen again {100 * reach(o['xyz'], m['xyz'][:2]):.0f} cm away "
                         f"(as {o.get('colour') or '?'}): {where}")
        else:
            lines.append(f"missed last time: {what}: not seen again within {100 * MISSED_RADIUS:.0f} cm")
    return lines


def is_new(obj, previous) -> bool:
    """Whether this detection was not on the table at the last check (previous: its objects; None: the first
    check, nothing is new): no object of the same shape within KNOWN_RADIUS."""
    return previous is not None and not any(
        p.get("name") == obj.get("name") and reach(obj["xyz"], p["xyz"][:2]) <= KNOWN_RADIUS for p in previous)


def order(item, base=None, points=None) -> tuple:
    """The sort key of a list: known objects first, then the missed ones, then the new ones. Within each, the most
    points first (points(object): the rules' points of the object in its bin, games/rules.py points; None: not
    used), then with the arm's base (an arm's own list): the tallest object first (its top, in HEIGHT_STEP steps: a
    tall object is the biggest obstacle for its neighbours' grasps), and of the same height the row nearest the arms
    first (the TABLE x, the axis in front of the arms). Without a base (the both and handoff lists): nearest first."""
    rank = 1 if item["missed"] else 2 if item.get("new") else 0
    score = -float(points(item["object"])) if points is not None else 0.0
    if base is None:
        return (rank, score, item.get("distance", 0.0))
    xyz = item["object"]["xyz"]
    # item["turn"] (room_first, by_room): its turn among the arm's objects, a pile taken apart from its outside
    return (rank, item.get("turn", 0), score, -round(float(xyz[2]) / HEIGHT_STEP), round(float(xyz[0]), 4))


def by_room(items, objects, base, points=None, room_first=None):
    """room_first [m] (None or 0: nothing): give each item of an arm's list its "turn": known / missed / new as
    always, then the objects whose two fingers have at least room_first of room between the other objects first (in
    the order as before: points, height, row), then the more crowded ones, the least crowded first; an object taken
    no longer stands in the others' way (planning/footprints.py peel_order). objects: every object on the table."""
    if not room_first or not items:
        return
    from planning.footprints import peel_order

    keys = [order(item, base, points) for item in items]
    turns = peel_order([item["object"] for item in items], objects, lambda i: (keys[i][0], *keys[i][2:]),
                       free=float(room_first))
    for item, turn in zip(items, turns):
        item["turn"] = turn


def side_of(xy, bases, centre_width):
    """The arm on whose side of the centre strip a TABLE point is: the strip is `centre_width` [m] wide, centred
    on the line halfway between the two arms' bases (perpendicular to the line joining them). None: in the strip,
    no strip (centre_width None or 0), or not exactly two arms."""
    if not centre_width or len(bases) != 2:
        return None
    side = Regions({arm: np.asarray(b, float)[:2] for arm, b in bases.items()}, centre_width / 2.0).of(xy)
    return None if side == "middle" else side


def make_lists(objects, bins, bases, max_reach, bin_colour, missed=(), previous=None, margin=0.0,
               misses_before_last=1, centre_width=None, points=None, room_first=None):
    """{"lists", "both", "handoff", "left"} (see the module's docstring) for these objects and bins. room_first [m]:
    an arm's list from the outside of a pile in (by_room). points:
    object -> its points (the rules'): the most first in each group of every list (order). missed: objects
    a grasp missed last time; previous: the objects of the last check (the new ones go to the end). margin: an
    arm's list only has objects no OTHER arm reaches even this much past --max-reach (its links and open jaws reach
    past the grasp point), so the arms never meet over them. misses_before_last: an object goes after the known
    ones only after this many misses (item["misses"]: so far; item["missed"]: that many or more). centre_width:
    an object both arms get near goes to the list of the arm on whose side of the centre strip it is (side_of),
    when that arm reaches it and its bin (item["side"]: True)."""
    lists = {arm: [] for arm in bases}
    both, handoff, left = [], [], []
    counts = missed_counts(objects, missed)
    for obj in objects:
        wanted = bin_colour(obj)
        if wanted is None:
            left.append((obj, "no rule for it"))
            continue
        same = [b for b in bins if b["colour"] == wanted]
        if not same:
            left.append((obj, f"no {wanted} bin"))
            continue
        near_first = sorted(bases, key=lambda arm: reach(obj["xyz"], bases[arm]))
        reach_object = [arm for arm in near_first if reach(obj["xyz"], bases[arm]) <= max_reach]
        owners = {}                                    # the arms that reach the object AND a bin of its colour
        for arm in reach_object:
            mine = [b for b in same if bin_in_reach(b, bases[arm], max_reach)]
            if mine:
                owners[arm] = min(mine, key=lambda b: box_reach(b, bases[arm]))
        # the arms that could get near it: within --max-reach plus the margin
        near_it = [arm for arm in bases if reach(obj["xyz"], bases[arm]) <= max_reach + margin]
        if len(owners) == 1 and len(near_it) == 1:      # only this arm gets there: no collision with the other
            (arm, box), = owners.items()
            lists[arm].append({"object": obj, "bin": box, "arm": arm, "distance": reach(obj["xyz"], bases[arm]),
                               "missed": False})
            continue
        side = side_of(obj["xyz"], bases, centre_width) if owners else None
        if side in owners:                             # both get near it, but it is on this arm's side of the strip
            lists[side].append({"object": obj, "bin": owners[side], "arm": side,
                                "distance": reach(obj["xyz"], bases[side]), "missed": False, "side": True})
            continue
        if owners:                                     # the other arm gets near it too: neither owns it
            nearest = next(iter(owners))
            both.append({"object": obj, "bin": owners[nearest], "bins": owners, "arm": None,
                         "distance": reach(obj["xyz"], bases[nearest]), "missed": False})
            continue
        reach_bin = [(arm, b) for arm in bases for b in same if bin_in_reach(b, bases[arm], max_reach)]
        if reach_object and reach_bin:                 # one arm reaches the object, another one its bin
            to, box = min(reach_bin, key=lambda ab: box_reach(ab[1], bases[ab[0]]))
            # "from": the arms that reach the object (they can put it down for "to", the arm that reaches its bin)
            handoff.append({"object": obj, "bin": box, "arm": None, "from": list(reach_object), "to": to,
                            "distance": reach(obj["xyz"], bases[reach_object[0]]), "missed": False})
        elif not reach_object:
            left.append((obj, "no arm reaches it"))
        else:
            left.append((obj, f"no arm reaches its {wanted} bin"))
    for items in [*lists.values(), both, handoff]:
        for item in items:
            item["new"] = is_new(item["object"], previous)
            item["misses"] = counts.get(id(item["object"]), 0)
            item["missed"] = item["misses"] >= max(1, int(misses_before_last))
    for arm, items in lists.items():
        by_room(items, objects, bases[arm], points, room_first)        # item["turn"]: from the outside of a pile
        items.sort(key=lambda item: order(item, bases[arm], points))   # known, missed, new; each most points first
    for items in (both, handoff):
        items.sort(key=lambda item: order(item, None, points))
    return {"lists": lists, "both": both, "handoff": handoff, "left": left}


def check_table_tree(look, bases, max_reach, bin_colour, wait=0.5, max_looks=None, margin=0.0, misses_before_last=1,
                     centre_width=None, points=None, room_first=None):
    """The tree of step 1 (see the module's docstring). It writes "objects", "bins", "lists", "both", "handoff"
    and "left" into the blackboard."""

    def detect_objects(bb):
        bb["objects"], bb["bins"] = look()             # one look gives both
        if not bb["objects"]:
            bb["why"] = "no object seen"
        return bool(bb["objects"])

    def detect_bins(bb):
        if not bb["bins"]:
            bb["why"] = "no bin seen"
        return bool(bb["bins"])

    def make_each_list(bb):
        bb.update(make_lists(bb["objects"], bb["bins"], bases, max_reach, bin_colour, bb.get("missed", ()),
                             bb.get("previous"), margin, misses_before_last, centre_width, points, room_first))
        bb["recheck"] = recheck(bb["objects"], bb.get("missed", ()), misses_before_last)
        return True

    return Sequence("check the table", [
        RepeatUntilSuccess("until something is found", Sequence("look", [
            Action("detect objects", detect_objects),
            Action("detect bins", detect_bins),
        ]), wait=wait, max_tries=max_looks),
        Action("make each arm's list", make_each_list),
    ])


def check_the_table(look, bases, max_reach, bin_colour, stop=None, wait=0.5, observer=None, missed=(),
                    max_looks=None, previous=None, margin=0.0, misses_before_last=1, centre_width=None, points=None,
                    room_first=None):
    """Run step 1 once; returns the blackboard (bb["ok"]: False when `stop` was set, or max_looks looks found nothing;
    max_looks None: it looks until something is found). bases: {arm: (x, y) or {"x", "y", ...}}. missed: objects a
    grasp missed last time (after the known ones); previous: the objects of the last check (None: this is the first;
    the others go to the end of their list)."""
    bases = {arm: np.asarray([b["x"], b["y"]] if isinstance(b, dict) else b[:2], float) for arm, b in bases.items()}
    bb = {"stop": stop, "missed": list(missed), "previous": None if previous is None else list(previous)}
    if observer is not None:
        bb["observer"] = observer
    bb["ok"] = check_table_tree(look, bases, max_reach, bin_colour, wait, max_looks, margin,
                                misses_before_last, centre_width, points, room_first).tick(bb)
    return bb


def describe(bb) -> str:
    """The lists as text, for the terminal."""
    def name(item):
        o = item["object"]
        return " ".join(p for p in (o.get("colour") or "?", o.get("size", ""), o.get("name", "?")) if p)

    def where(o):
        return f"x {o['xyz'][0]:.2f} y {o['xyz'][1]:.2f}"

    lines = [f"Seen: {len(bb.get('objects', []))} object(s), {len(bb.get('bins', []))} bin(s)"]
    for arm, items in bb.get("lists", {}).items():
        lines.append(f"{arm}: {len(items)} object(s)")
        lines += [f"  {i + 1}. {name(it)} ({where(it['object'])}, {100 * it['distance']:.0f} cm) -> "
                  f"{it['bin']['colour']} bin" + ("  (missed last time)" if it.get("missed") else
                                                  "  (new)" if it.get("new") else "")
                  for i, it in enumerate(items)]
    shared = bb.get("both", [])
    lines.append(f"both list (both arms get near it: nobody takes it yet): {len(shared)} object(s)")
    lines += [f"  - {name(it)} ({where(it['object'])}) -> {it['bin']['colour']} bin" for it in shared]
    handoff = bb.get("handoff", [])
    lines.append(f"handoff list (no owner yet): {len(handoff)} object(s)")
    lines += [f"  - {name(it)} ({where(it['object'])}) -> {it['bin']['colour']} bin" for it in handoff]
    lines += bb.get("recheck", [])
    for obj, why in bb.get("left", []):
        lines.append(f"left: {name({'object': obj})} ({where(obj)}): {why}")
    return "\n".join(lines)
