"""The load each arm carries during a round, from its motor currents: the bowl's weight confirms its grasp when the
camera cannot (round.py VERIFY), and every round's graph is saved (outputs/rice_pour_load_*.csv / .png)."""
import csv
import time

import numpy as np

from core import paths
from rice_pour import pouring
from rice_pour.pouring import Stopped

LOAD_JOINTS = ("shoulder_lift", "elbow_flex")       # the joints that carry the weight


class LoadRecorder:
    """Every motor's current of both arms, sampled after motor commands (pouring.remember_commands' after_send hook:
    the same thread as the motion, so the serial bus is never used twice at once) and while waiting; per arm the
    load = |shoulder_lift| + |elbow_flex| current. The state is recorded with every sample (graph shading)."""

    def __init__(self, robots, period=0.1):
        from hardware.gripper import GRIPPER_MA_PER_UNIT

        self.robots, self.period, self.ma = robots, period, GRIPPER_MA_PER_UNIT
        self.rows, self.state, self.t0, self.last, self.fig = [], "", time.monotonic(), {}, None
        for robot in robots.values():
            robot.after_send = self.sample

    def sample(self, robot, force=False):
        now = time.monotonic()
        if not force and now - self.last.get(robot.arm_name, 0.0) < self.period:
            return
        self.last[robot.arm_name] = now
        try:
            raw = robot.bus.sync_read("Present_Current", normalize=False)
        except Exception:                               # noqa: BLE001 - a missed reading is not an error
            return
        t = round(now - self.t0, 3)
        for motor, value in raw.items():
            value = int(value)
            self.rows.append((t, self.state, robot.arm_name, motor,
                              round((value & 0x7FFF) * self.ma * (-1 if value & 0x8000 else 1), 1)))

    def load(self, arm, seconds=0.6):
        """The arm's load now [mA]: |shoulder_lift| + |elbow_flex| current, the median over `seconds` of readings
        (the arm holding still)."""
        robot = self.robots[arm]
        end, values = time.monotonic() + seconds, []
        while time.monotonic() < end:
            if pouring.STOP.is_set():
                raise Stopped()
            n = len(self.rows)
            self.sample(robot, force=True)
            got = {m: c for (_, _, a, m, c) in self.rows[n:] if a == arm}
            if all(j in got for j in LOAD_JOINTS):
                values.append(sum(abs(got[j]) for j in LOAD_JOINTS))
            time.sleep(0.05)
        return float(np.median(values)) if values else float("nan")

    def detach(self):
        for robot in self.robots.values():
            robot.after_send = None

    def draw(self, notes=()):
        import matplotlib
        matplotlib.use("Agg")                           # only saved as a picture: no window
        import matplotlib.pyplot as plt

        if self.fig is None:
            self.fig, axes = plt.subplots(2 * len(self.robots), 1, sharex=True,
                                          figsize=(12, 2.6 * 2 * len(self.robots)), squeeze=False)
            self.axes = axes[:, 0]
        series = {}
        for t, _, arm, motor, ma in self.rows:
            ts, ms = series.setdefault((arm, motor), ([], []))
            ts.append(t)
            ms.append(ma)
        for i, arm in enumerate(self.robots):
            top, bottom = self.axes[2 * i], self.axes[2 * i + 1]
            top.clear()
            bottom.clear()
            parts = [series.get((arm, j)) for j in LOAD_JOINTS]
            if all(parts):
                n = min(len(p[0]) for p in parts)
                top.plot(parts[0][0][:n], np.abs(parts[0][1][:n]) + np.abs(parts[1][1][:n]), color="k", lw=1.5,
                         label="load |shoulder_lift| + |elbow_flex|")
            top.set_title(f"{arm}: load (the weight it carries)")
            top.set_ylabel("mA")
            for (a, motor), (ts, ms) in sorted(series.items()):
                if a == arm:
                    bottom.plot(ts, ms, lw=1, label=motor)
            bottom.set_title(f"{arm}: every motor's current")
            bottom.set_ylabel("mA")
            for ax in (top, bottom):
                ax.grid(alpha=0.3)
                ax.legend(loc="upper left", fontsize=7, ncol=6)
        self.axes[-1].set_xlabel("time [s]")
        self._shade()
        if notes:
            self.fig.suptitle("  |  ".join(notes), fontsize=9)

    def _shade(self):
        spans, last = [], None
        for t, state, *_ in self.rows:
            if state != last:
                spans.append([state, t, t])
                last = state
            spans[-1][2] = t
        colours = {"POUR": "tab:orange", "GRASP": "tab:blue", "TRANSPORT": "tab:green", "PUT_DOWN": "tab:purple"}
        for ax in self.axes:
            for state, a, b in spans:
                if state and b > a:
                    ax.axvspan(a, b, alpha=0.08, color=colours.get(state, "grey"))
        for state, a, b in spans:
            if state and b > a:
                self.axes[0].text(a, self.axes[0].get_ylim()[1], state, fontsize=6, va="top", rotation=90)

    def save(self, notes=()):
        if not self.rows:
            return None
        stamp = time.strftime("%Y%m%d_%H%M%S")
        paths.OUTPUTS.mkdir(parents=True, exist_ok=True)
        path = paths.OUTPUTS / f"rice_pour_load_{stamp}.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t_s", "state", "arm", "motor", "current_ma"])
            writer.writerows(self.rows)
        try:
            self.draw(notes=notes)
            self.fig.savefig(path.with_suffix(".png"), dpi=110, bbox_inches="tight")
            import matplotlib.pyplot as plt

            plt.close(self.fig)
        except Exception as error:                      # noqa: BLE001 - the csv is there anyway
            print(f"load graph: no picture ({error})")
        print(f"load: {path.relative_to(paths.ROOT)} (+ .png)")
        return path
