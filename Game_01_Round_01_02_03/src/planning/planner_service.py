"""A planner per arm, so planning runs in parallel with the other arm's planning and with the arm's own moves.

    planner = ArmPlanner("follower_pink", args)            # mode "process" (default) or "thread"
    future = planner.submit(task, start_q, obstacles, args) # returns at once
    plans, grasp_z, log = future.result()                   # (raises RuntimeError: no plan)
    planner.close()

mode "process": each arm plans in a process of its own (its own PyBullet and its own reused planning world,
planning/pick_planner.py planning_world), so both arms plan at the same time and planning does not hold up the
moving threads. mode "thread": in this process, one plan at a time for both arms (PLAN_LOCK), as before.

The planner's printout (planning 'grasp' ..., planned grasp ...) is returned as `log` instead of printed, so a plan
made ahead of time (state_machine/arm_worker.py prefetch) only prints when it is used.
"""
from __future__ import annotations

import contextlib
import io
import multiprocessing
import sys
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

MODES = ("process", "thread")


class PlanError(RuntimeError):
    """No plan: the reason, and the planner's printout up to then (log)."""

    def __init__(self, message, log=""):
        super().__init__(message)
        self.log = log

    def __reduce__(self):                      # so it crosses from the planner's process with its log
        return PlanError, (str(self), self.log)


def _init_child(paths, allow_urdf_limits):
    for path in reversed(paths):
        if path not in sys.path:
            sys.path.insert(0, path)
    import planning.ik

    planning.ik.ALLOW_URDF_LIMITS = allow_urdf_limits


def _plan(task, start_q, obstacles, args, handoff_xyz, capture):
    from planning.pick_planner import PLAN_LOCK, PlanTimeout, plan_task

    buffer = io.StringIO()
    with PLAN_LOCK, (contextlib.redirect_stdout(buffer) if capture else contextlib.nullcontext()):
        try:
            plans, z = plan_task(task, start_q, obstacles, args, handoff_xyz)
        except PlanTimeout as error:                   # out of time: its progress goes back with it
            error.log = buffer.getvalue()
            raise
        except RuntimeError as error:
            raise PlanError(str(error), buffer.getvalue()) from None
    plans = [(label, [list(map(float, q)) for q in path]) for label, path in plans]
    return plans, float(z), buffer.getvalue()


def _sweep(arm, start_q, obstacles, args, lines, capture):
    from planning.pick_planner import PLAN_LOCK, plan_sweep

    buffer = io.StringIO()
    with PLAN_LOCK, (contextlib.redirect_stdout(buffer) if capture else contextlib.nullcontext()):
        try:
            plans = plan_sweep(arm, start_q, obstacles, args, lines)
        except RuntimeError as error:
            raise PlanError(str(error), buffer.getvalue()) from None
    return [(label, [list(map(float, q)) for q in path]) for label, path in plans], buffer.getvalue()


def _warm(arm, start_q, args):
    """Build the arm's planning world now (~1 s), before the first real plan needs it."""
    from planning.pick_planner import PLAN_LOCK, planning_world

    with PLAN_LOCK:
        planning_world(arm, start_q, args)
    return True


class ArmPlanner:
    def __init__(self, arm, args, mode="process", start_q=None, workers=1):
        if mode not in MODES:
            raise ValueError(f"planner mode {mode!r}: one of {MODES}")
        self.arm, self.mode, self.args, self.start_q = arm, mode, args, start_q
        self.workers = workers
        self._start()

    def _start(self):
        arm, mode, args, start_q = self.arm, self.mode, self.args, self.start_q
        if mode == "process":
            import planning.ik

            self.pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init_child,
                                            initargs=(list(sys.path), planning.ik.ALLOW_URDF_LIMITS))
        else:
            self.pool = ThreadPoolExecutor(1, thread_name_prefix=f"plan-{arm}")
        self.warm = None                                    # the new process's start (its planning world built)
        if start_q is not None and not getattr(args, "gui", False):
            self.warm = self.pool.submit(_warm, arm, list(start_q), args)

    def restart(self):
        """A new planner process (after the old one stopped: e.g. killed, or out of memory)."""
        try:
            self.pool.shutdown(wait=False, cancel_futures=True)
        except Exception:                                   # noqa: BLE001 - it is gone anyway
            pass
        self._start()

    def abort(self):
        """Stop the plan running now (mode "process": the planner process is ended, its work lost) and start a new
        process. Mode "thread" cannot stop a running plan: it finishes in the background."""
        if self.mode == "process":
            processes = list((getattr(self.pool, "_processes", None) or {}).values())
            with contextlib.suppress(Exception):           # first shut down: the old pool starts no new process
                self.pool.shutdown(wait=False, cancel_futures=True)
            for process in processes:
                with contextlib.suppress(Exception):
                    process.terminate()
            self._start()

    def result(self, future, timeout=None):
        """future.result(); past `timeout` [s] (None: no limit) the plan is stopped (abort) and PlanTimeout raised.
        The time a new planner process takes to start (after an abort: seconds on Windows) does not count."""
        warm = self.warm
        if timeout is not None and warm is not None and not warm.done():
            with contextlib.suppress(Exception):
                warm.result()
        try:
            return future.result(timeout=timeout)
        except FutureTimeout:
            from planning.pick_planner import PlanTimeout

            self.abort()
            raise PlanTimeout(f"no plan within {timeout:.1f} s: the planner was stopped") from None

    def plan(self, task, start_q, obstacles, args, handoff_xyz=None, timeout=None):
        """submit(...).result(), restarting the planner process once if it has stopped. timeout [s]: see result."""
        from concurrent.futures.process import BrokenProcessPool

        started = time.monotonic()
        try:
            return self.result(self.submit(task, start_q, obstacles, args, handoff_xyz), timeout)
        except BrokenProcessPool:
            print(f"  {self.arm}: the planner process stopped; starting a new one")
            self.restart()
            left = None if timeout is None else max(0.0, timeout - (time.monotonic() - started))
            return self.result(self.submit(task, start_q, obstacles, args, handoff_xyz), left)

    def submit(self, task, start_q, obstacles, args, handoff_xyz=None) -> Future:
        """Plan the task (planning/pick_planner.py plan_task) without waiting: a Future of (plans, grasp z, log)."""
        capture = self.mode == "process"       # threads share stdout: capturing one would swallow the others' output
        return self.pool.submit(_plan, task, list(map(float, start_q)), obstacles, args, handoff_xyz, capture)

    def sweep(self, start_q, obstacles, args, lines):
        """Plan a sweep through a pile (planning/pick_planner.py plan_sweep): (plans, log). RuntimeError: none."""
        lines = [[list(map(float, point)) for point in path] for path in lines]
        return self.pool.submit(_sweep, self.arm, list(map(float, start_q)), obstacles, args, lines,
                                self.mode == "process").result()

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
