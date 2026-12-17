"""What the arms are doing, as events, for the live views (monitor/): a small thread-safe publish / subscribe.

    from core import telemetry
    telemetry.subscribe(fn)                       # fn(event: dict) is called for every event, from any thread
    telemetry.publish("move", arm="follower_pink", step="grasp", path=[...], gripper=45.0)

Every event is a dict with "kind" and "t" (time.monotonic()) plus its own fields. The kinds:
    rice      what, ...                         the round (src/rice_pour/round.py): round, go, state, skip, fail,
                                                warn, arm (its job, what it holds), result
    plan      arm, task, plans, target          the planned joint paths of a grasp [(step, [q, ...]), ...]
    move      arm, step, path, gripper          the arm starts along a joint path
    moved     arm, step, ok                     ... and has finished it
    joints    arm, q, gripper                   measured joint angles [rad] while moving (about 25 per second)

Nothing listens unless a script subscribes: publishing is then a no-op. A subscriber that raises is dropped (a view
must never stop an arm). core imports nothing from the project, so every package may publish.
"""
from __future__ import annotations

import threading
import time

_LOCK = threading.Lock()
_SUBSCRIBERS: list = []


def subscribe(fn) -> None:
    with _LOCK:
        if fn not in _SUBSCRIBERS:
            _SUBSCRIBERS.append(fn)


def unsubscribe(fn) -> None:
    with _LOCK:
        if fn in _SUBSCRIBERS:
            _SUBSCRIBERS.remove(fn)


def publish(kind: str, **fields) -> None:
    if not _SUBSCRIBERS:
        return
    deliver({"kind": kind, "t": time.monotonic(), **fields})


def deliver(event: dict) -> None:
    """Hand an event to every subscriber."""
    with _LOCK:
        listeners = list(_SUBSCRIBERS)
    for fn in listeners:
        try:
            fn(event)
        except Exception as error:                          # noqa: BLE001 - a view must never stop an arm
            print(f"(live view {getattr(fn, '__qualname__', fn)} stopped: {error})")
            unsubscribe(fn)
