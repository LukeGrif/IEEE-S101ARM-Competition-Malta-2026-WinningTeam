"""Pick and place, the simple behaviour tree: the round and step 2 (pick and place). Step 1 is
state_machine/check_table.py.

    check the table                      once, both arms home: every arm's list
    ⇉ both arms at the same time, each ON ITS OWN (no arm ever waits for the other):
      ↻ each arm
        ├─ next object from MY list; after my own objects (shared_work): the both list's objects I take to my bin,
        │    then the handoff list's ones I reach: put down on the OTHER arm's side (a free spot), where it finds
        │    them in its own list at its next check (the centre strip rule)
        │    in the area both arms reach (the object or its drop point)? one arm at a time: while the other arm
        │    works there, my next object outside it first (none: wait for the area). With the centre strip
        │    (centre_width) that area is the strip and the other arm's side: my own side needs no turn
        │    plan from where the arm is now (or the plan made ahead while the last object was carried, when
        │    nothing changed); no plan within plan_timeout (5 s): given up, the object to the end of my list,
        │    its plan going on later from where it stopped (the grasp options tried kept; tried again while
        │    each plan gets further, else left on the table for now) → go to it (the wrist turning WHILE moving)
        │    → close (by current)
        │    ├─ HOLDING → carry (jaws level WHILE moving) → release → next object, from where it is (no home)
        │    ├─ HOLDING, for the other arm → put it down on its side → leave → home → next object
        │    └─ MISSED  → back off → home → check the table for MY list
        └─ my list done → home → check the table for MY list (new objects?); nothing: wait and look again

Checking the table for one arm (the other one keeps working, maybe over the table):
    - only this arm's list is made again: the objects of the other arm's list (and the one in its gripper) are left
      out, and its list is not touched;
    - an object of my old list that is not seen now (the other arm may hide it) is kept where it was;
    - the order (check_table.py): known objects first, then the ones missed last time, then the new ones.

The other arm's side (an object, drop point or put-down spot there): an arm goes there only while that arm is
between objects; that arm then starts no new object until the visitor is home again (Table.start).

An object dropped while carried counts as missed. A move with the object held that does not arrive stops that arm
where it is (nothing is released somewhere unplanned); the other arm goes on.

The arm actions are state_machine/arm_worker.py TaskActions (plan, grasp, lift, carry, level, release, home): the real
motors and gripper, or simulation/run.py SimActions in the simulator (simulation/simple.py).
"""
from __future__ import annotations

import itertools
import threading
import time
import traceback

import numpy as np

from core import telemetry
from state_machine.check_table import KNOWN_RADIUS, check_the_table, describe, order
from state_machine.coordinator import BIN_SHAPE, DIRECT, TO_HANDOFF, Regions, Task, bin_drop, reach


class Board:
    """Stands in for the coordinator TaskActions expects: the arm's state text, and peek(): the arm's next object,
    for the plan made ahead while the current one is carried (TaskActions._prefetch_next)."""

    def __init__(self):
        self.arm_state = {}
        self.pending = {}                                   # arm -> its objects still to do (arm_loop's list)
        self.table = None

    def set_state(self, arm, text):
        self.arm_state[arm] = text

    def peek(self, arm, exclude=None):
        """The object this arm would take next, as arm_loop chooses it (the shared area: only if it is free or this
        arm's), or None."""
        for task in list(self.pending.get(arm, [])):
            if task is exclude or task.shape["state"] != "todo" or task.shape.get("busy"):
                continue
            if task.kind != DIRECT:                        # a put-down on the other side: planned when it starts
                continue
            if self.table is not None and self.table.needs_area(arm, task) \
                    and self.table.area_owner not in (None, arm):
                continue
            return task
        return None


def shape_mark(o, opening):
    """A detection as the planner's mark of an object."""
    label = " ".join(part for part in (o.get("colour") or "?", o.get("size", ""), o["name"],
                                       "(lying)" if o.get("lying") else "") if part)
    return {"kind": "shape", "name": o["name"], "object_colour": o.get("colour"), "colour": o.get("colour"),
            "size": o.get("size", ""), "xyz": o["xyz"], "yaw": o.get("yaw"), "state": "todo", "label": label,
            "open_cmd": opening(o), "source": o.get("source", id(o)), "pixel": o.get("pixel"),
            # lying on its side (perception/lying.py): yaw is its long axis, extent (across, along it) [m]
            "lying": bool(o.get("lying")), "extent": o.get("extent")}


def box_mark(b):
    return {"kind": "box", "colour": b["colour"], "xyz": b["xyz"], "yaw": b.get("yaw"), "state": "todo",
            "conf": b.get("conf", 1.0)}


def same_place(a, b) -> bool:
    """Whether two objects (detections or marks) are the same one: same shape within KNOWN_RADIUS."""
    return a.get("name") == b.get("name") and reach(a["xyz"], np.asarray(b["xyz"], float)[:2]) <= KNOWN_RADIUS


CARRY_LANE = 0.06        # a detection this close to the line from another arm's object to its bin: it is carried [m]


def theirs(o, others) -> bool:
    """Whether a detection belongs to the other arm's list: one of its objects, or (for the object it holds now,
    lifted) anywhere on the way from where it was to its bin (up in the gripper, seen from above)."""
    for task in others:
        if same_place(o, task.shape):
            return True
        if task.shape["state"] == "held":             # lifted: in the gripper, somewhere on its way
            a = np.asarray(task.shape["xyz"], float)[:2]
            goal = task.shape.get("handoff_to") if task.kind == TO_HANDOFF else None   # put down on the other side
            b = np.asarray(task.box["xyz"] if goal is None else goal, float)[:2]
            p = np.asarray(o["xyz"], float)[:2]
            t = float(np.clip((p - a) @ (b - a) / max(float((b - a) @ (b - a)), 1e-9), 0.0, 1.0))
            if np.linalg.norm(p - (a + t * (b - a))) <= CARRY_LANE:
                return True
    return False




class LookCamera:
    """What an arm sees when it looks again (args.relook, round 3: a judge moves objects and bins), from the round's
    look() (the ZED, or the simulated table): find_object / find_bin as state_machine/arm_worker.py TaskActions
    locate_object and bin_still_there ask them (`since` is not used: look() itself waits for fresh frames)."""

    def __init__(self, look, args):
        self.look, self.args = look, args

    def find_object(self, shape, since=None, marks=None):
        """The same object (shape and size; the colour may flicker, so a same-colour one first) nearest to where it
        was (arm_worker.same_object: farther than --redetect-radius only one that is not another object still to
        do): (xyz, pixel, yaw), or None."""
        from state_machine.arm_worker import same_object

        objects, _ = self.look()
        same = [o for o in objects if o.get("name") == shape.get("name")
                and (not o.get("size") or not shape.get("size") or o["size"] == shape["size"])]
        coloured = [o for o in same if o.get("colour") == shape.get("object_colour")]
        radius = getattr(self.args, "redetect_radius", 0.12)
        best = same_object(coloured, shape, marks, radius) or same_object(same, shape, marks, radius)
        return None if best is None else (best["xyz"], best.get("pixel"), best.get("yaw"))

    def find_bin(self, box, since=None):
        """The bin of that colour nearest to where it was (anywhere in view: a judge may move it far): (xyz, yaw),
        or None. A quick look (--bin-look-frames frames, 2: the arm waits for it, holding the object), not the
        table check's vote."""
        frames = getattr(self.args, "bin_look_frames", 2)
        try:
            _, bins = self.look(frames=frames)
        except TypeError:                                   # a look() without frames (the simulator)
            _, bins = self.look()
        same = [b for b in bins if b.get("colour") == box["colour"]]
        if not same:
            return None
        best = min(same, key=lambda b: float(np.linalg.norm(np.asarray(b["xyz"], float)[:2]
                                                            - np.asarray(box["xyz"], float)[:2])))
        return best["xyz"], best.get("yaw")


OBJECT_HALF = 0.03       # an object's half width as far as the put-down spot and the centre strip go [m]
SPOT_STEP = 0.01         # the grid of candidate put-down spots [m]
SPOT_SPACING = 0.04      # the spots tried for one object at least this far apart [m]


def handoff_spots(obj, giver, receiver, objects, bins, bases, max_reach, centre_width, settings):
    """Where the giver may put an object down for the receiver (TABLE (x, y), best first; [] when nowhere): on the
    receiver's side, clear of the centre strip by the object's half width, at least min_x in front of the bases
    (TABLE x); between receiver_min and receiver_reach from the receiver's base (an easy pick, not where its own
    links sweep) and between giver_min and giver_inside inside the giver's --max-reach; at least clearance from every other
    object's centre and bin_clearance outside every bin (its footprint as a circle). Nearest the object first (the
    shortest carry), each next one at least SPOT_SPACING from the ones before; at most `spots`."""
    clearance = float(settings.get("clearance", 0.08))
    bin_clear = float(settings.get("bin_clearance", 0.04))
    receiver_reach = float(settings.get("receiver_reach", 0.30))
    receiver_min = float(settings.get("receiver_min", 0.20))   # not at its base: its own links sweep there
    giver_min = float(settings.get("giver_min", 0.15))
    min_x = float(settings.get("min_x", 0.12))                 # in front of the arms, not on the line of their bases
    inside = float(settings.get("giver_inside", 0.03))
    count = int(settings.get("spots", 3))
    half = BIN_SHAPE.get("half") or (0.05, 0.066)
    bin_radius = float(np.hypot(*half))               # the bin's footprint, any angle, as a circle
    here = np.asarray(obj["xyz"], float)[:2]
    others = [np.asarray(o["xyz"], float)[:2] for o in objects if not same_place(o, obj)]
    boxes = [np.asarray(b["xyz"], float)[:2] for b in bins]
    g, r = np.asarray(bases[giver], float)[:2], np.asarray(bases[receiver], float)[:2]
    strip = (centre_width or 0.0) + 2 * OBJECT_HALF   # clear of the strip by the object's half width
    regions = Regions({giver: g, receiver: r}, strip / 2.0)
    lo = np.minimum(g, r) - max_reach
    hi = np.maximum(g, r) + max_reach
    candidates = []
    for x in np.arange(max(lo[0], min_x), hi[0] + 1e-9, SPOT_STEP):  # in front of the arms only
        for y in np.arange(lo[1], hi[1] + 1e-9, SPOT_STEP):
            p = np.array([x, y])
            if regions.of(p) != receiver:
                continue
            if not receiver_min <= reach(p, r) <= receiver_reach or not giver_min <= reach(p, g) <= max_reach - inside:
                continue
            if any(np.linalg.norm(p - q) < clearance for q in others):
                continue
            if any(np.linalg.norm(p - q) < bin_radius + bin_clear for q in boxes):
                continue
            candidates.append((float(np.linalg.norm(p - here)), p))
    candidates.sort(key=lambda c: c[0])
    chosen = []
    for _, p in candidates:
        if all(np.linalg.norm(p - q) >= SPOT_SPACING for q in chosen):
            chosen.append(p)
        if len(chosen) >= count:
            break
    return [(float(p[0]), float(p[1])) for p in chosen]


def shared_tasks(arm, bb, table, others, settings):
    """What an arm with its own list done takes (args.shared_work enabled): the both list's objects it can take to
    its bin (DIRECT), and the handoff list's objects it reaches whose bin the other arm reaches (TO_HANDOFF: put
    down on that arm's side, handoff_spots). Not the other arm's (others). Both list first (one move each), then the
    handoff list (two moves each), the most points first within each."""
    boxes = {id(b): box_mark(b) for b in bb["bins"]}
    tasks, ranks = [], []
    points = table_points(table)
    for it in bb.get("both", []):
        if arm not in it.get("bins", {}) or theirs(it["object"], others):
            continue
        shape = table.opening_for(arm, shape_mark(it["object"], table.opening))
        box = it["bins"][arm]
        shape["colour"], shape["misses"] = box["colour"], it.get("misses", 0)
        tasks.append(Task(next(table.ids), DIRECT, arm, shape, boxes[id(box)]))
        ranks.append((0, order(it, None, points)))
    for it in bb.get("handoff", []):
        to = it.get("to")
        if arm not in it.get("from", []) or to in (None, arm) or to not in table.bases or theirs(it["object"], others):
            continue
        spots = handoff_spots(it["object"], arm, to, bb["objects"], bb["bins"], table.bases, table.max_reach,
                              table.centre, settings)
        if not spots:
            print(f"  {arm}: no free spot on {short(to)}'s side to put the {it['object']['name']} down")
            continue
        shape = table.opening_for(arm, shape_mark(it["object"], table.opening))
        shape["colour"], shape["misses"] = it["bin"]["colour"], it.get("misses", 0)
        shape["handoff_to"], shape["handoff_spots"] = spots[0], spots[1:]
        tasks.append(Task(next(table.ids), TO_HANDOFF, arm, shape, boxes[id(it["bin"])], then_arm=to))
        ranks.append((1, order(it, None, points)))
    return [t for _, t in sorted(zip(ranks, tasks), key=lambda rt: rt[0])]


class Table:
    """What the arms share while each works on its own: the planner's marks (every object still on the table and the
    bins: what each arm's plans avoid), each arm's claimed objects (its list still to do, the one in its gripper
    included), the last check's objects (to tell new ones) and the Task ids."""

    def __init__(self, marks, opening):
        self.lock = threading.Lock()
        self.marks, self.opening = marks, opening
        self.claimed = {}                                   # arm -> [tasks]
        self.stuck = set()                                  # the arms whose last pass placed or tried nothing (no
                                                            # plan): they keep no other arm waiting
        self.busy = set()                                  # the arms with objects in their list now (a waiting
                                                            # arm looks again while another one changes the table)
        self.bases, self.max_reach, self.margin = {}, 0.45, 0.02   # for the shared area (play sets them)
        self.area_owner = None                              # the arm working in the shared area now, or None
        self.centre = None                                  # the centre strip's width [m] (play: args.centre_width)
        self.gripper = {}                                   # arm -> its taught gripper opening (0-100), if any
        self.gripper_small = {}                             # arm -> {shape or None: opening for small ones (0-100)}
        self.previous = None
        self.ids = itertools.count(1)
        self.active = {}                                    # arm -> the task it works on now (None: between tasks)
        self.visit = None                                   # (arm, other arm): an arm works on the other arm's side
        self.want = {}                                      # arm -> the arm whose side it waits to go into
        self.claim_lock = threading.Lock()                  # one arm at a time takes objects (check_for)
        self.coming = {}                                    # arm -> objects put down for it, not looked for yet

    def in_area(self, xy) -> bool:
        """Whether a TABLE point is in the area both arms reach (each base within --max-reach plus --shared-margin:
        the arm's links and the open jaws reach past the grasp point)."""
        return len(self.bases) > 1 and all(reach(xy, b) <= self.max_reach + self.margin for b in self.bases.values())

    def needs_area(self, arm, task) -> bool:
        """Whether doing this task takes the arm into the shared area: the object there, or its drop point. With the
        centre strip (args.centre_width) the shared area is the strip and the other arm's side: an object and drop
        point both on the arm's own side need no turn (each arm works its side at the same time)."""
        base = self.bases.get(arm)
        if base is None:
            return False
        points = self._points(arm, task)
        if self.centre and len(self.bases) == 2:
            regions = Regions(self.bases, self.centre / 2.0)
            return any(regions.of(xy) != arm for xy in points)
        return any(self.in_area(xy) for xy in points)

    def _points(self, arm, task):
        """Where a task takes the arm: the object, and its drop point over the bin (or, put down for the other arm,
        the spot on that arm's side)."""
        spot = task.shape.get("handoff_to") if task.kind == TO_HANDOFF else None
        end = bin_drop(task.box, self.bases[arm]) if spot is None else np.asarray(spot, float)[:2]
        return [np.asarray(task.shape["xyz"], float)[:2], end]

    def other_side(self, arm, task):
        """The other arm, when this task takes the arm onto that arm's side of the centre strip (its object, drop
        point or put-down spot there), else None."""
        if not self.centre or len(self.bases) != 2 or arm not in self.bases:
            return None
        regions = Regions(self.bases, self.centre / 2.0)
        sides = {regions.of(xy) for xy in self._points(arm, task)}
        return next((a for a in self.bases if a != arm and a in sides), None)

    def start(self, arm, task):
        """Whether the arm may start this task now: (True, "") and it is this arm's (the shared area taken when it
        needs it), or (False, why it waits). The other arm's side: only while that arm is between objects (it does
        not start a new one of its own while this arm is waiting for that, nor while this arm works there)."""
        with self.lock:
            side = self.other_side(arm, task)
            if self.visit is not None and self.visit[1] == arm:
                return False, "the other arm works on my side"
            if side is None and arm in self.want.values():
                return False, "the other arm waits to put an object down on my side"
            needs = self.needs_area(arm, task)
            if needs and self.area_owner not in (None, arm):
                return False, "the other arm works in the shared area"
            if side is not None:
                if self.active.get(side) is not None or self.visit is not None:
                    self.want[arm] = side                  # the other arm lets this one in after its object
                    return False, "waiting for the other arm to finish its object (then onto its side)"
                self.visit = (arm, side)
            if needs:
                self.area_owner = arm
            self.want.pop(arm, None)                       # it waits for nothing now
            self.active[arm] = task
            return True, ""

    def finish(self, arm):
        """The arm's task is over (it may still be over the shared area or the other side: free_area, once home)."""
        with self.lock:
            self.active[arm] = None

    def take_area(self, arm) -> bool:
        with self.lock:
            if self.area_owner in (None, arm):
                self.area_owner = arm
                return True
            return False

    def free_area(self, arm):
        with self.lock:
            if self.area_owner == arm:
                self.area_owner = None
            if self.visit is not None and self.visit[0] == arm:   # back from the other arm's side
                self.visit = None

    def others(self, arm):
        """The other arms' tasks still to do or under way."""
        with self.lock:
            return [t for a, tasks in self.claimed.items() if a != arm for t in tasks
                    if t.shape["state"] in ("todo", "held")]

    def opening_for(self, arm, shape):
        """The arm's taught gripper opening (config/games/pick_and_place_simple.yaml) replaces the object's own,
        for the opening before the grasp and at the release; a small object: the arm's gripper_small_mm opening
        (an object of unknown size: the taught one)."""
        small = self.gripper_small.get(arm) or {}
        if shape.get("size") == "small" and (shape.get("name") in small or None in small):
            # its shape's own (gripper_small_mm_by_shape), else every small object's (gripper_small_mm)
            shape["open_cmd"] = float(small.get(shape.get("name"), small.get(None)))
        elif self.gripper.get(arm) is not None:
            shape["open_cmd"] = float(self.gripper[arm])
        return shape

    def update(self, arm, bb, tasks):
        """After a check for `arm`: its new tasks; the marks become the other arms' claimed objects, this arm's, and
        every other object seen now (left, both, handoff: obstacles), with the bins seen now."""
        with self.lock:
            self.claimed[arm] = list(tasks)
            claimed = [t.shape for ts in self.claimed.values() for t in ts if t.shape["state"] in ("todo", "held")]
            others = [t for a, ts in self.claimed.items() if a != arm for t in ts]
            rest = [shape_mark(o, self.opening) for o in bb["objects"]
                    if not any(same_place(o, s) for s in claimed) and not theirs(o, others)]
            self.marks[:] = claimed + rest + [box_mark(b) for b in bb["bins"]]
            self.previous = bb["objects"]

    def done(self, arm, shape):
        with self.lock:
            if arm in self.claimed:
                self.claimed[arm] = [t for t in self.claimed[arm] if t.shape is not shape]


def table_points(table):
    """The rules' points of an object (its detection or its mark: "name", "size"), from the round's score
    (RoundScore.points), or None (no score: the lists keep their order without points)."""
    score = getattr(table, "score", None)
    return None if score is None else score.points


def check_for(arm, look, bases, args, bin_colour, table, stop, tried, old, watch, first=False):
    """Check the table for one arm: (its new tasks, the blackboard), or (None, bb) when nothing was found (stop, or
    3 looks without --watch). tried: the objects this arm missed or placed since its last check; old: its tasks not
    tried yet (kept where they were when not seen now)."""
    telemetry.publish("simple", block="check the table", status="running", info=f"{short(arm)} looking ...")
    telemetry.publish("simple_arm", arm=arm, step="check", object="")
    started = time.monotonic()
    bb = check_the_table(look, bases, args.max_reach, bin_colour, stop, getattr(args, "look_wait", 0.5),
                         missed=tried, max_looks=None if watch or first else 3, previous=table.previous,
                         margin=getattr(args, "shared_margin", 0.02),
                         misses_before_last=getattr(args, "misses_before_last", 1),
                         centre_width=getattr(args, "centre_width", None), points=table_points(table),
                         room_first=getattr(args, "room_first", None))
    if not bb["ok"]:
        return None, bb
    with table.claim_lock:                                 # one arm at a time takes objects
        others = table.others(arm)
        items = [it for it in bb["lists"].get(arm, []) if not theirs(it["object"], others)]
        boxes = {id(b): box_mark(b) for b in bb["bins"]}
        tasks, ranks = [], []
        for it in items:
            shape = table.opening_for(arm, shape_mark(it["object"], table.opening))
            shape["colour"] = it["bin"]["colour"]               # the colour of the bin it goes in (as the game's marks)
            shape["misses"] = it.get("misses", 0)               # missed so far: the end of the list after enough
            tasks.append(Task(next(table.ids), DIRECT, arm, shape, boxes[id(it["bin"])]))
            ranks.append(order(it, bases[arm], table_points(table)))
        hidden = [t for t in old if not any(same_place(o, t.shape) for o in bb["objects"])]
        for t in hidden:                                         # not seen now (the other arm in the way?): where it was
            t.id = next(table.ids)
            tasks.append(t)
            # a known one, where it was (room_first: after the known ones seen now, whose turns are from this look)
            ranks.append(order({"missed": False, "object": t.shape,
                                "turn": len(items) if any("turn" in it for it in items) else 0},
                               bases[arm], table_points(table)))
        tasks = [t for _, t in sorted(zip(ranks, tasks), key=lambda rt: rt[0])]   # known, missed, new; like a grid
        shared = []
        settings = getattr(args, "shared_work", None) or {}
        if settings.get("enabled"):                         # after my own list: the both and handoff lists
            shared = shared_tasks(arm, bb, table, others, settings)
            tasks = tasks + shared                          # my own objects first (tried, planned or not), then these
        table.update(arm, bb, tasks)
        bb["arm"], bb["tasks"] = arm, tasks
    lines = [f"\n{arm}: checked the table ({bb.get('tries', {}).get('until something is found', 1)} look(s), "
             f"{time.monotonic() - started:.1f} s): {len(tasks)} object(s) in its list"]
    lines += [f"  {i + 1}. {t.shape['label']} (x {t.shape['xyz'][0]:.2f} y {t.shape['xyz'][1]:.2f}) -> "
              + (f"put down on {short(t.then_arm)}'s side at x {t.shape['handoff_to'][0]:.2f} y "
               f"{t.shape['handoff_to'][1]:.2f} (its {t.box['colour']} bin)" if t.kind == TO_HANDOFF else
               f"{t.box['colour']} bin") + ("  (not seen now: where it was)" if t in hidden else "")
              + ("  (shared: after its own list)" if t in shared else "") for i, t in enumerate(tasks)]
    lines += [f"  {line}" for line in bb.get("recheck", [])]
    if others:
        lines.append(f"  ({len(others)} object(s) of the other arm's list left out)")
    bb["text"] = "\n".join(lines)
    telemetry.publish("simple", block="check the table", status="done",
                      info=f"{short(arm)}: {len(tasks)} in its list\n{len(bb['objects'])} objects, {len(bb['bins'])} "
                           f"bins\nboth {len(bb['both'])}  handoff {len(bb['handoff'])}  left {len(bb['left'])}")
    return tasks, bb


def sweep_due(settings, failed) -> bool:
    """Whether the arm sweeps now: config/games/pick_and_place_simple.yaml sweep enabled, after_failures plans
    failed in a row (no pick in between), and fewer than max_sweeps sweeps so far in the round."""
    if not settings.get("enabled"):
        return False
    return (failed["n"] >= int(settings.get("after_failures", 15))
            and failed["sweeps"] < int(settings.get("max_sweeps", 6)))


def sweep_lines_for(arm, shapes, table, settings):
    """The lines this arm may sweep along now (planning/sweep.py sweep_lines), best first: through the most crowded
    of `shapes` (the objects that had no plan), on the arm's own side of the table (anywhere it reaches while it
    holds the area both arms reach), off the bins and inside the tape."""
    from planning.sweep import sweep_lines

    objects = [m for m in table.marks if m["kind"] == "shape" and m["state"] in ("todo", "failed")]
    bins = [m for m in table.marks if m["kind"] == "box"]
    stuck = [s for s in shapes if any(s is m for m in objects)]
    others = [b for a, b in table.bases.items() if a != arm]
    own = None
    if table.centre and len(table.bases) == 2 and table.area_owner != arm:
        regions = Regions(table.bases, table.centre / 2.0)
        own = lambda xy: regions.of(xy) == arm
    return sweep_lines(stuck, objects, bins, table.bases[arm], others[0] if others else None, table.max_reach,
                       own, settings.get("tape"), settings)


def short(arm):
    return arm.replace("follower_", "")


def bin_checked_over_it(w, bb):
    """Round 3, over the bin before the release: its bin looked at again (TaskActions.bin_still_there over_bin).
    Moved: the arm goes on to its new place by the way planned again (carry_to_bin follows it). No way there: carried
    back and put down where it was picked (False, bb["why"] "bin moved")."""
    before = dict(bb["plans"]).get("over box")
    if not w.bin_still_there(bb, over_bin=True):
        return False
    if dict(bb["plans"]).get("over box") is not before:  # planned again: to the bin where it is now
        return w.carry_to_bin(bb)
    return True


def arm_loop(arm, tasks, w, check, stop, out, table, watch, lists=None):
    """One arm on its own (see the module's docstring): its list, then (after a miss, or the list done) home, a check
    of the table for this arm, and the new list. check(tried, old) -> (tasks or None, bb). lists: at most this many
    lists (None: no limit; the first one included). out: this arm's results {"placed", "missed", "no_plan",
    "stopped", "checks"}."""
    current = {"object": ""}

    def tell(step):                                         # the live view (monitor/simple_tree_view.py)
        telemetry.publish("simple_arm", arm=arm, step=step, object=current["object"], placed=len(out["placed"]),
                          missed=len(out["missed"]))

    done_lists, last_text = 0, None
    # sweep (config/games/pick_and_place_simple.yaml): the plans that failed in a row, and the objects they were for
    sweeping = dict(getattr(w.args, "sweep", None) or {})
    failed = {"n": 0, "shapes": [], "sweeps": 0}
    waiting = {"why": None, "since": 0.0}                   # why this arm waits for the other one, for the log
    while not stop.is_set():
        tried, old, progress = [], [], False
        pending = list(tasks)
        timed_out = set()                                   # id()s of tasks whose plan took too long in this list
        with table.lock:                                   # an arm with nothing to do no longer keeps others waiting
            (table.busy.add if pending else table.busy.discard)(arm)
        if isinstance(getattr(w, "coordinator", None), Board):
            w.coordinator.pending[arm] = pending            # the plan made ahead takes the next of these
        while pending:
            if stop.is_set():
                break
            # the area both arms reach: one arm at a time. Its objects need it; while the other arm holds it, the
            # next object outside it is done first (none: wait until the area is free)
            # the other arm's side (a put-down there, or its object): only while that arm is between objects
            task, why = None, ""
            for t in pending:
                ok, reason = table.start(arm, t)
                if ok:
                    task = t
                    break
                why = why or reason
            if task is None:
                w.say(f"waiting: {why}")
                tell("wait for the area")
                if waiting["why"] != why:                   # in the log once, when it starts or its reason changes
                    waiting.update(why=why, since=time.monotonic())
                    print(f"  {arm}: WAITING ({len(pending)} object(s) left in its list): {why}", flush=True)
                stop.wait(0.3)
                continue
            if waiting["why"] is not None:
                print(f"  {arm}: goes on after waiting {time.monotonic() - waiting['since']:.0f} s", flush=True)
                waiting.update(why=None)
            pending.remove(task)
            keep_area = False
            try:
                print(f"\n{task.label()}"
                      + ("  (in the shared area: the other arm keeps out)" if table.area_owner == arm else ""))
                bb = {"task": task}
                current["object"] = task.shape["label"]
                task.shape["busy"] = True                        # this arm works on it (still on the table: "todo",
                                                                 # an obstacle for the other arm's plans until lifted)
                if isinstance(getattr(w, "camera", None), LookCamera) and getattr(w.args, "relook", False):
                    # round 3: where is it now?
                    w.say(f"look: {task.shape['label']}")
                    tell("look")
                    granted = (table.other_side(arm, task), table.needs_area(arm, task))
                    if not w.locate_object(bb):             # not seen, or out of reach now
                        task.shape["busy"] = False
                        print(f"  {arm}: {bb.get('why', 'not seen')}: left for the next check of the table")
                        out["no_plan"].append(task.shape)
                        continue
                    if (table.other_side(arm, task), table.needs_area(arm, task)) != granted:
                        task.shape["busy"] = False          # moved onto the other arm's side or into the shared
                        pending.append(task)                # area: asked for again (Table.start), after the others
                        print(f"  {arm}: it was moved where the other arm may work: after my other objects")
                        continue
                w.say(f"plan: {task.shape['label']}")
                tell("plan")
                if not w.plan(bb):
                    task.shape["busy"] = False
                    failed["n"] += 1
                    if not any(s is task.shape for s in failed["shapes"]):
                        failed["shapes"].append(task.shape)
                    if sweep_due(sweeping, failed) and not stop.is_set():
                        # nothing can be picked: push the pile apart, go home and look again
                        print(f"\n  {arm}: {failed['n']} plans in a row failed: a sweep through the pile "
                              f"(sweep {failed['sweeps'] + 1} of at most {int(sweeping.get('max_sweeps', 6))})")
                        w.say("sweep")
                        tell("sweep")
                        swept = w.sweep(sweep_lines_for(arm, failed["shapes"], table, sweeping))
                        failed.update(n=0, shapes=[])
                        if swept:
                            failed["sweeps"] += 1
                            progress = True                 # the table has changed: look again at once
                            old = []                        # pushed objects are not where they were
                            keep_area = True                # freed once home
                            break
                    if task.kind == TO_HANDOFF and task.shape.get("handoff_spots"):   # put down elsewhere
                        task.shape["handoff_to"] = task.shape["handoff_spots"].pop(0)
                        task.shape.pop("plan_progress", None)     # the grasp options tried were for the old spot
                        pending.insert(0, task)
                        print(f"  {arm}: {bb.get('why', 'no plan')}: trying the next spot on "
                              f"{short(task.then_arm)}'s side (x {task.shape['handoff_to'][0]:.2f} "
                              f"y {task.shape['handoff_to'][1]:.2f})")
                        continue
                    # too slow: to the end of the list, its plan to go on from where it stopped; again while each
                    # plan gets further (more grasp options tried), else once
                    if bb.get("timeout") and (bb.get("progress") or id(task) not in timed_out):
                        timed_out.add(id(task))
                        pending.append(task)
                        print(f"  {arm}: {bb.get('why')}: to the end of its list")
                        continue
                    print(f"  {arm}: {bb.get('why', 'no plan')}: left on the table for now")
                    out["no_plan"].append(task.shape)
                    task.shape["busy"] = False
                    continue
                failed.update(n=0, shapes=[])               # a plan: the pile can be picked from
                w.say(f"pick: {task.shape['label']}")
                tell("go to it")
                holding = w.grasp(bb)                           # go to it (the wrist turning on the way), close by current
                if not holding:
                    print(f"  {arm}: {bb.get('why', 'missed')}: home, then this arm checks the table again")
                    w.say("missed")
                    tell("missed")
                    out["missed"].append(task.shape)
                    tried.append(dict(name=task.shape["name"], colour=task.shape["object_colour"], xyz=task.shape["xyz"],
                                      how="missed", misses=task.shape.get("misses", 0) + 1))
                    task.shape["state"], task.shape["busy"] = "failed", False   # still on the table: an obstacle
                    table.done(arm, task.shape)
                    bb["missed"] = True
                    if dict(bb.get("plans", [])).get("lift") is not None:
                        bb.setdefault("opening", task.shape.get("open_cmd", 100.0))   # back off with the jaws as opened
                        w.back_off(bb)
                    old = [t for t in pending if t.shape["state"] == "todo"]
                    progress = True
                    keep_area = True                        # still over the shared area: freed once home
                    break
                w.say(f"place: {task.shape['label']}")
                tell("carry")
                lifted = w.lift(bb)
                if lifted:
                    task.shape["state"] = "held"                # off the table: no obstacle at its old place any more
                if task.kind == TO_HANDOFF:                     # put down on the other arm's side, for that arm
                    put = (lifted and w.still_holding(bb) and w.place_on_dropoff(bb)
                           and (tell("release") or True) and w.release(bb))
                    progress = True
                    if put:
                        w.leave_dropoff(bb)
                        spot = np.asarray(bb["handoff_xyz"], float)
                        task.shape["state"], task.shape["busy"] = "handoff", False   # an obstacle where it stands now
                        task.shape["handoff_xyz"], task.shape["xyz"] = spot, spot
                        table.done(arm, task.shape)
                        out["handed"].append(task.shape)
                        with table.lock:                    # the other arm looks for it before it ends
                            table.coming[task.then_arm] = table.coming.get(task.then_arm, 0) + 1
                        print(f"  {arm}: put down on {short(task.then_arm)}'s side at x {spot[0]:.2f} y "
                              f"{spot[1]:.2f}: {short(task.then_arm)} finds it at its next check")
                        tell("home")
                        w.home({"released": True})          # out of the other arm's side before it goes on
                        continue
                    placed = False
                else:
                    # its bin still there? after the lift (args.bin_relook: every round in it), and in round 3
                    # (args.relook) once more over it, before the release
                    looks = isinstance(getattr(w, "camera", None), LookCamera)
                    over = looks and getattr(w.args, "relook", False)
                    # args.home_before_drop (round 3): home with the object held, and the bin looked for from there
                    from_home = looks and getattr(w.args, "home_before_drop", False)
                    placed = (lifted and w.still_holding(bb)
                              and (not from_home or (tell("home, object held") or True) and w.bin_from_home(bb))
                              and (not looks or from_home or w.bin_still_there(bb))   # after the lift
                              and w.carry_to_bin(bb)
                              and (not over or bin_checked_over_it(w, bb))      # over it, before the release
                              and (w.jaws_level(bb) or w.level_jaws(bb)) and w.still_holding(bb)
                              and (tell("release") or True) and w.release(bb))
                progress = True
                if placed:
                    task.shape["state"] = "placed"
                    if getattr(table, "score", None) is not None:   # in the bin its rule gave it
                        table.score.placed(task.shape)
                    table.done(arm, task.shape)
                    out["placed"].append(task.shape)
                    tried.append(dict(name=task.shape["name"], colour=task.shape["object_colour"], xyz=task.shape["xyz"],
                                      how="placed", misses=task.shape.get("misses", 0) + 1))
                    print(f"  {arm}: in the {task.box['colour']} bin")
                elif bb.get("why") == "bin moved":         # put back where it was picked: no way to the bin
                    print(f"  {arm}: its {task.box['colour']} bin moved out of reach of a plan: put back, home, "
                          f"then this arm checks the table again")
                    task.shape["state"], task.shape["busy"] = "failed", False   # where it was: an obstacle
                    table.done(arm, task.shape)
                    old = [t for t in pending if t.shape["state"] == "todo"]
                    keep_area = True                        # freed once home
                    break
                elif bb.get("halt"):
                    print(f"  {arm}: {bb.get('why')} while holding it: this arm STOPS where it is (the other goes on)")
                    out["stopped"] = True
                    w.say(f"STOPPED: {bb.get('why')}")
                    tell("stopped")
                    with table.lock:
                        table.claimed.pop(arm, None)
                    keep_area = True                        # it stands where it stopped: the other arm keeps out
                    return
                else:
                    print(f"  {arm}: {bb.get('why', 'not placed')}: home, then this arm checks the table again")
                    out["missed"].append(task.shape)           # dropped on the way: looked for again, after the known ones
                    tried.append(dict(name=task.shape["name"], colour=task.shape["object_colour"], xyz=task.shape["xyz"],
                                      how="missed", misses=task.shape.get("misses", 0) + 1))
                    task.shape["state"], task.shape["busy"] = "failed", False   # where it was: an obstacle (unknown)
                    table.done(arm, task.shape)
                    old = [t for t in pending if t.shape["state"] == "todo"]
                    keep_area = True                        # somewhere on its way: freed once home
                    break
            finally:
                table.finish(arm)                           # between objects: the other arm may come to my side
                if not keep_area:
                    table.free_area(arm)
        done_lists += 1
        current["object"] = ""
        if tasks:                                           # an idle arm is home already
            tell("home")
            w.home({"released": True})
            w.say("home")
        table.free_area(arm)                                # home: out of the shared area
        if stop.is_set() or (lists is not None and done_lists >= lists):
            break
        with table.lock:                                    # stuck: a pass with a list but no object planned
            (table.stuck.add if (tasks and not progress) else table.stuck.discard)(arm)
        if not progress and tasks:                          # nothing of the list could be planned
            if table.busy - table.stuck - {arm}:            # the other arm changes the table: look again soon
                print(f"  {arm}: no object of its list could be planned: looking again while the other arm works")
                stop.wait(2.0)
            elif not watch:
                print(f"  {arm}: no object of its list could be planned: done")
                break
            else:
                stop.wait(5.0)
        tasks, bb = check(tried, old)
        out["checks"] += 1
        if tasks is None:
            if not stop.is_set():
                print(f"\n{arm}: nothing on the table any more: done")
            break
        if bb["text"] != last_text:                         # an idle arm watching an unchanged table: printed once
            print(bb["text"])
            last_text = bb["text"]
        with table.lock:
            coming = table.coming.pop(arm, 0)               # put down for me before this check: seen now, or gone
        if not tasks:
            if not watch and not coming and not (table.busy - table.stuck - {arm}):
                print(f"{arm}: nothing in its list: done")
                break
            w.say("waiting for objects")
            tell("check")
            stop.wait(max(1.0, getattr(w.args, "look_wait", 0.5)))
    tell("done")
    w.say("done")


class RoundScore:
    """The round's points as the tree sees them (games/rules.py points): each object it placed in its bin adds its
    points (bin == the rule's bin) or takes them off (another bin). bonus: completion_bonus, set at the end when
    every object is in its correct bin before the time is up. text(): "score 12 (5 objects)" for the windows."""

    def __init__(self, points=lambda shape: 0):
        self.points = points                        # shape mark -> its points
        self.lock = threading.Lock()
        self.total, self.right, self.wrong, self.bonus = 0, 0, 0, 0

    def placed(self, shape, correct=True):
        p = int(self.points(shape))
        with self.lock:
            self.total += p if correct else -p
            self.right += bool(correct)
            self.wrong += not correct

    def text(self) -> str:
        with self.lock:
            s = f"score {self.total + self.bonus} ({self.right} in their bin"
            s += f", {self.wrong} in a wrong one" if self.wrong else ""
            return s + (f", +{self.bonus} bonus)" if self.bonus else ")")


class RoundClock:
    """The round's clock: from the start of the round (play), at most `limit` [s] (args.round_time; None: no limit).
    text(): "time 01:23 / 05:00" for the windows; it stops counting when the round ends."""

    def __init__(self, limit=None):
        self.limit = float(limit) if limit else None
        self.started = self.ended = None

    def start(self):
        self.started, self.ended = time.monotonic(), None

    def end(self):
        if self.started is not None and self.ended is None:
            self.ended = time.monotonic()

    def elapsed(self) -> float:
        if self.started is None:
            return 0.0
        return (self.ended if self.ended is not None else time.monotonic()) - self.started

    def up(self) -> bool:
        return self.limit is not None and self.elapsed() >= self.limit

    def text(self) -> str:
        mmss = lambda s: f"{int(s) // 60:02d}:{int(s) % 60:02d}"
        return f"time {mmss(self.elapsed())}" + (f" / {mmss(self.limit)}" if self.limit else "") \
            + (" TIME UP" if self.up() else "")


def play(look, bases, args, actions, marks, bin_colour, opening, stop, watch=False, rounds=None, on_check=None,
         gripper=None, clock=None, score=None, gripper_small=None, before_start=None):
    """The round (_play) on the round's clock (clock, else a new RoundClock(args.round_time)): when its time is up,
    `stop` is set: no arm starts a new object, an object in the gripper is still placed, then the arms go home.
    Returns _play's summary with "time" (s) and "time_up".
    before_start() -> bool (config/games/pick_and_place_simple.yaml wait_for_enter): called once the table is
    checked and each arm's first object is PLANNED (plan_first_objects), before any arm moves: it waits for the
    go (Enter) and brings the arms home; False: the round ends there. The clock starts when it returns."""
    clock = clock if clock is not None else RoundClock(getattr(args, "round_time", None))
    finished, timed = threading.Event(), {"up": False}

    def watch_time():
        while not finished.wait(0.2):
            if clock.up() and not stop.is_set():
                timed["up"] = True
                print(f"\nTIME UP ({clock.text()}): no new object; an object held is placed, then the arms go home")
                telemetry.publish("simple", block="pick and place", status="running", info="time up: finishing")
                stop.set()
                return

    def start_clock():
        clock.start()
        threading.Thread(target=watch_time, name="round clock", daemon=True).start()

    def gate():
        go = bool(before_start())
        if go:
            start_clock()
        return go

    if before_start is None:
        start_clock()
    try:
        summary = _play(look, bases, args, actions, marks, bin_colour, opening, stop, watch, rounds, on_check,
                        gripper, score, gripper_small, gate if before_start is not None else None)
    finally:
        finished.set()
        clock.end()
    summary["time"], summary["time_up"] = clock.elapsed(), timed["up"]
    print(f"Round time: {clock.text()}")
    return summary


def plan_first_objects(tasks, actions, table):
    """Before the round starts: for each arm, the plan of the first object of its list that has one (at most
    FIRST_TRIES of them, from the home pose, no time limit), kept as its plan made ahead (TaskActions.plan_first);
    that object goes to the front of the arm's list. Both arms plan at the same time. An arm whose first object
    needs the area both arms reach leaves it to the arm before it (one arm at a time in there)."""
    area = {"owner": None}
    lock = threading.Lock()

    def one(arm):
        w, started = actions[arm], time.monotonic()
        tried = 0
        for task in list(tasks[arm]):
            if task.kind != DIRECT:
                continue
            with lock:
                if table.needs_area(arm, task):
                    if area["owner"] not in (None, arm):
                        continue
                    area["owner"] = arm
            tried += 1
            ok, log = w.plan_first(task)
            if ok:
                tasks[arm].remove(task)
                tasks[arm].insert(0, task)
                how = [line.strip() for line in log.splitlines() if " grasp" in line and arm in line][-1:]
                print(f"  {arm}: PLAN READY for {task.shape['label']} ({time.monotonic() - started:.1f} s)"
                      + (f": {how[0].split(': ', 1)[-1]}" if how else ""), flush=True)
                return
            with lock:
                if area["owner"] == arm:
                    area["owner"] = None
            print(f"  {arm}: no plan for {task.shape['label']} ({log.splitlines()[-1] if log else 'no plan'})",
                  flush=True)
            if tried >= FIRST_TRIES:
                break
        print(f"  {arm}: no plan made before the start (it plans when the round starts)", flush=True)

    print("\nPlanning each arm's first object (nothing moves) ...", flush=True)
    threads = [threading.Thread(target=one, args=(arm,), name=f"{arm} first plan", daemon=True) for arm in tasks
               if tasks[arm]]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


FIRST_TRIES = 5          # plan_first_objects: at most this many of an arm's objects are tried for its first plan


def _play(look, bases, args, actions, marks, bin_colour, opening, stop, watch=False, rounds=None, on_check=None,
          gripper=None, score=None, gripper_small=None, before_start=None):
    """Check the table once for every arm (all home), then each arm on its own (arm_loop) at the same time. watch (the
    real game): an arm never ends by itself, it keeps looking for new objects until stop is set (Ctrl+C); else (the
    simulator) an arm ends when its list is empty, or 3 looks find nothing. rounds: at most this many lists per arm
    (None: no limit). marks: the list TaskActions plan with (kept here). on_check(bb): after each check (bb["arm"]:
    whose list, None for the first, shared one). gripper: {arm: its taught opening (0-100) or None}. Returns
    {"checks", "placed", "missed", "stopped"}."""
    bases = {arm: np.asarray([b["x"], b["y"]] if isinstance(b, dict) else b[:2], float)   # config/arms.yaml: dicts
             for arm, b in bases.items()}
    table = Table(marks, opening)
    table.gripper = dict(gripper or {})
    table.gripper_small = dict(gripper_small or {})
    table.bases, table.max_reach = dict(bases), float(args.max_reach)
    table.margin = float(getattr(args, "shared_margin", 0.02))
    table.centre = getattr(args, "centre_width", None)
    table.score = score
    for w in actions.values():
        if isinstance(getattr(w, "coordinator", None), Board):
            w.coordinator.table = table
        if (getattr(args, "relook", False) or getattr(args, "bin_relook", False)) and getattr(w, "camera", None) is None:
            w.camera = LookCamera(look, args)              # the arm looks again: its bin (bin_relook), and in round 3
                                                           # (relook) its object before the grasp too
    summary = {"checks": 0, "placed": 0, "missed": 0, "handed": 0, "stopped": []}
    telemetry.publish("simple", block="check the table", status="running", info="both arms home: looking ...")
    bb = check_the_table(look, bases, args.max_reach, bin_colour, stop, getattr(args, "look_wait", 0.5),
                         margin=getattr(args, "shared_margin", 0.02),
                         misses_before_last=getattr(args, "misses_before_last", 1),
                         centre_width=getattr(args, "centre_width", None), points=table_points(table),
                         room_first=getattr(args, "room_first", None))
    if not bb["ok"]:
        return summary
    summary["checks"] += 1
    print(f"\nChecked the table ({bb.get('tries', {}).get('until something is found', 1)} look(s))")
    print(describe(bb))
    boxes = {id(b): box_mark(b) for b in bb["bins"]}
    tasks = {}
    for arm, items in bb["lists"].items():
        tasks[arm] = []
        for it in items:
            shape = table.opening_for(arm, shape_mark(it["object"], opening))
            shape["colour"] = it["bin"]["colour"]
            shape["misses"] = it.get("misses", 0)
            tasks[arm].append(Task(next(table.ids), DIRECT, arm, shape, boxes[id(it["bin"])]))
        table.claimed[arm] = list(tasks[arm])
    table.update(next(iter(tasks)), bb, tasks[next(iter(tasks))])
    bb["arm"] = None
    if on_check is not None:
        on_check(bb)
    lists = bb["lists"]
    telemetry.publish("simple", block="check the table", status="done", info="\n".join([
        f"{len(bb['objects'])} objects, {len(bb['bins'])} bins",
        "  ".join(f"{short(a)} {len(v)}" for a, v in lists.items()),
        f"both {len(bb['both'])}  handoff {len(bb['handoff'])}  left {len(bb['left'])}"]))
    telemetry.publish("simple", block="pick and place", status="running", info="each arm on its own")
    out = {arm: {"placed": [], "missed": [], "no_plan": [], "handed": [], "stopped": False, "checks": 0}
           for arm in tasks}
    if before_start is not None:                            # wait_for_enter: the first plans, then the go
        plan_first_objects(tasks, actions, table)
        for arm in tasks:
            table.claimed[arm] = list(tasks[arm])           # the first planned object is now first
        if not before_start() or stop.is_set():
            print("Not started: no arm has moved")
            return summary

    def check(arm):
        def again(tried, old):
            active = {a: b for a, b in bases.items() if not out.get(a, {}).get("stopped")}
            new, cbb = check_for(arm, look, active, args, bin_colour, table, stop, tried, old, watch)
            if new is not None and on_check is not None:
                on_check(cbb)
            return new, cbb
        return again

    def run(arm):
        try:
            arm_loop(arm, tasks[arm], actions[arm], check(arm), stop, out[arm], table, watch, rounds)
        except Exception:                                   # noqa: BLE001 - this arm stops; the other goes on
            traceback.print_exc()
            print(f"{arm}: stopped after an error (see above)")
            out[arm]["stopped"] = True
        finally:
            with table.lock:
                table.busy.discard(arm)
                table.claimed.pop(arm, None)
                table.want.pop(arm, None)
                table.active[arm] = None
                if table.visit is not None and table.visit[0] == arm:
                    table.visit = None

    shared = bool((getattr(args, "shared_work", None) or {}).get("enabled"))   # an empty list may get shared work
    threads = [threading.Thread(target=run, args=(arm,), name=f"{arm} pick and place", daemon=True) for arm in tasks
               if tasks[arm] or watch or (shared and (bb["both"] or bb["handoff"]))]
    table.busy = {arm for arm in tasks if tasks[arm]}
    for t in threads:
        t.start()
    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:                               # Ctrl+C: each arm ends its object, then goes home
        stop.set()
        for t in threads:
            t.join()
        raise
    for arm, r in out.items():
        summary["checks"] += r["checks"]
        summary["placed"] += len(r["placed"])
        summary["missed"] += len(r["missed"])
        summary["handed"] += len(r["handed"])
        if r["stopped"]:
            summary["stopped"].append(arm)
    telemetry.publish("simple", block="pick and place", status="done",
                      info=f"{summary['placed']} placed, {summary['missed']} missed")
    print(f"\nPick and place: {summary['placed']} placed, {summary['missed']} missed"
          + (f", {summary['handed']} put down for the other arm" if summary["handed"] else "")
          + (f"; stopped: {', '.join(summary['stopped'])}" if summary["stopped"] else ""))
    return summary
