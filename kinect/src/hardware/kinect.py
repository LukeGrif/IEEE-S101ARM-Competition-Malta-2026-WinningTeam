"""The Xbox 360 Kinect (Kinect v1, model 1414/1473) through libfreenect, and a made-up one to test without it.

    from hardware.kinect import Kinect, FakeKinect
    kinect = Kinect()                    # the first Kinect plugged in (raises SystemExit with what to check)
    rgb, depth = kinect.video(), kinect.depth()   # RGB uint8 480 x 640; depth uint16 mm (0 = no reading), the
                                                  # depth registered to the colour camera: the same pixels
    tilt_deg, accel = kinect.state()     # the tilt and the accelerometer (m/s2; freenect: y up, z forward)
    kinect.close()

Kinect(mirror=True) flips its pictures left-right (not needed for ours). One freenect device for frames, motor and
LED (the sync API opened it twice: LIBUSB_ERROR_BUSY). FakeKinect: the
other team's table as the Kinect would see it (the H frame's uprights, cubes, a tower, their two arms), with noise.
The callback driver uses the Python freenect binding. The calibrated observer can also use Ubuntu's native driver
(sudo apt install freenect) via hardware/kinect_rgbd.py. The Kinect needs its mains adapter.
Seen and labelled by perception/kinect.py; live view: python dev/kinect/kinect_view.py.
"""
from __future__ import annotations


import cv2
import numpy as np

# Kinect v1 colour camera intrinsics (typical; good enough for viewing). The registered depth lies on this camera.
FX, FY, CX, CY = 525.0, 525.0, 319.5, 239.5


class FakeKinect:
    """A made-up scene, seen as the Kinect would: the camera 55 cm over the table, tilted 25 deg down, looking across
    our table (masked out) to the other team's: the H frame's two uprights at 1.4 m, two loose cubes, a tower of
    6 cubes and the other team's two arms (50 cm apart) behind it. To check the windows and the detection without the hardware."""

    HEIGHT, PITCH, EDGE = 0.55, np.radians(25.0), 0.03
    tilt, accel = -25.0, (0.0, 9.81 * np.cos(np.radians(25.0)), -9.81 * np.sin(np.radians(25.0)))
    TABLE = (-0.85, 0.85, 0.30, 2.40)                     # x from, to; z from, to [m] (world: x right, y up, z ahead)

    def __init__(self):
        e, top = self.EDGE, -self.HEIGHT
        boxes = [  # (x0, x1, y0, y1, z0, z1), RGB
            ((-0.30, -0.26, top, top + e, 0.80, 0.84), (200, 40, 40)),          # our cubes (masked out)
            ((0.10, 0.14, top, top + e, 0.90, 0.94), (40, 60, 200)),
            ((-0.37, -0.33, top, 0.30, 1.40, 1.44), (170, 170, 175)),           # the H frame: 40 mm uprights
            ((0.33, 0.37, top, 0.30, 1.40, 1.44), (170, 170, 175)),
            ((-0.35, 0.35, 0.26, 0.30, 1.40, 1.44), (170, 170, 175)),           # its crossbar (out of view)
            ((-0.20, -0.20 + e, top, top + e, 1.80, 1.80 + e), (200, 40, 40)),  # loose cubes
            ((0.05, 0.05 + e, top, top + e, 1.70, 1.70 + e), (40, 160, 40)),
            ((0.22, 0.22 + e, top, top + 6 * e, 1.95, 1.95 + e), (40, 60, 200)),  # a tower of 6
            ((-0.29, -0.21, top, top + 0.36, 2.25, 2.33), (230, 140, 60)),       # the other team's arms, 50 cm
            ((0.21, 0.29, top, top + 0.36, 2.25, 2.33), (230, 140, 60)),         # apart (centre to centre)
        ]
        self._depth, self._rgb = self._render(boxes)

    def _render(self, boxes):
        v, u = np.mgrid[0:480, 0:640].astype(np.float64)
        dx, dy = (u - CX) / FX, (v - CY) / FY                       # camera ray (x right, y down, z = 1)
        c, s = np.cos(self.PITCH), np.sin(self.PITCH)
        ray = np.stack([dx, -c * dy - s, -s * dy + c], -1)          # in the world; t along it = the camera's z depth
        best = np.full(u.shape, np.inf)
        rgb = np.zeros((480, 640, 3), np.uint8)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -self.HEIGHT / ray[..., 1]                          # the table plane
            x, z = t * ray[..., 0], t * ray[..., 2]
            x0, x1, z0, z1 = self.TABLE
            hit = (t > 0) & (x > x0) & (x < x1) & (z > z0) & (z < z1)
            best[hit] = t[hit]
            rgb[hit] = (150, 120, 90)
            rgb[hit & (z > 1.2) & (z < 1.25)] = (240, 240, 240)     # a tape line where the other table starts
            for (bx0, bx1, by0, by1, bz0, bz1), colour in boxes:   # ray-box (slabs)
                lo = np.stack([(bx0 / ray[..., 0]), (by0 / ray[..., 1]), (bz0 / ray[..., 2])], -1)
                hi = np.stack([(bx1 / ray[..., 0]), (by1 / ray[..., 1]), (bz1 / ray[..., 2])], -1)
                near = np.nanmax(np.minimum(lo, hi), -1)
                far = np.nanmin(np.maximum(lo, hi), -1)
                hit = (near <= far) & (near > 0) & (near < best)
                best[hit] = near[hit]
                rgb[hit] = colour
        depth = np.where(np.isfinite(best), best * 1000.0, 0).astype(np.uint16)
        depth[:, :8] = 0                                           # no reading at the left edge, as on the real one
        return depth, rgb

    def video(self, ir=False):
        img = self._rgb.copy()
        if ir:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return img

    def depth(self):
        d = self._depth.astype(np.int32) + np.random.default_rng().integers(-4, 5, self._depth.shape)
        d[self._depth == 0] = 0                                    # a few mm of noise, as on the real one
        return d.astype(np.uint16)

    def set_tilt(self, deg):
        self.tilt = float(np.clip(deg, -30, 30))

    def set_led(self, n):
        pass

    def state(self):
        return self.tilt, self.accel

    def close(self):
        pass


class Kinect:
    """The real Kinect through ONE freenect device (frames by callback, motor, LED, accelerometer). The sync API
    (sync_get_video) opens the device a second time, which fails with LIBUSB_ERROR_BUSY once the motor is open.
    mirror: True flips the colour and the depth left-right (thrower.kinect.mirror). Our Kinect's pictures are as seen
    from behind it (checked: the arm on its right is on the right of the picture), so the default leaves them.

    libusb is serviced all the time by a thread of its own (freenect.base_runloop: process_events without holding
    Python's lock), as freenect-glview does. The Kinect streams depth and colour without pause; servicing it only
    when a frame was asked for (as before) left its USB buffers full while a frame was being processed or drawn, and
    the packets that came then were lost ("[Stream 70] Invalid magic", "Lost too many packets": no usable frame).
    video() / depth() hand out the latest frames. The motor, the LED, the tilt state and a colour <-> IR switch are
    run by that thread between two rounds of events (libfreenect is not called from two threads at once)."""

    def __init__(self, index=0, mirror=False):
        import queue
        import threading

        self.mirror = bool(mirror)
        try:
            import freenect
        except ImportError as error:
            raise SystemExit(f"{error}: install the bindings (see the top of this file), or try --fake") from error
        self.f = f = freenect
        self.ctx = f.init()
        if self.ctx is None:
            raise SystemExit("freenect could not start (libusb)")
        if f.num_devices(self.ctx) <= index:
            f.shutdown(self.ctx)
            raise SystemExit("no Kinect found: is it plugged in and powered (the mains adapter)?")
        self.dev = f.open_device(self.ctx, index)
        if self.dev is None:
            f.shutdown(self.ctx)
            raise SystemExit("could not open the Kinect: is another program (freenect-glview) still using it?")
        self.depth_format = getattr(f, "DEPTH_REGISTERED", f.DEPTH_MM)     # mm, lined up with the colour image
        self._video = self._depth = None
        self._video_count = self._depth_count = 0
        self._frames = threading.Condition()
        self._jobs = queue.Queue()
        self._stopping = threading.Event()
        self.ir = False
        f.set_depth_mode(self.dev, f.RESOLUTION_MEDIUM, self.depth_format)
        f.set_video_mode(self.dev, f.RESOLUTION_MEDIUM, f.VIDEO_RGB)
        f.set_depth_callback(self.dev, self._on_depth)
        f.set_video_callback(self.dev, self._on_video)
        f.start_depth(self.dev)
        f.start_video(self.dev)
        self._thread = threading.Thread(target=self._loop, name="kinect usb", daemon=True)
        self._thread.start()
        if not self._wait(5.0):
            self.close()
            raise SystemExit("no Kinect frames in 5 s: try another USB port (USB 2.0), or freenect-glview")

    # ---- the USB thread
    def _loop(self):
        f = self.f

        def between(ctx):                          # after each round of events: the queued jobs, or stop
            while True:
                try:
                    job, done = self._jobs.get_nowait()
                except Exception:                  # noqa: BLE001 - queue.Empty: nothing to do
                    break
                try:
                    done["result"] = job()
                except Exception as error:         # noqa: BLE001 - handed back to the caller
                    done["error"] = error
                done["event"].set()
            if self._stopping.is_set():
                raise f.Kill()

        if hasattr(f, "base_runloop"):
            f.base_runloop(self.ctx, between)      # process_events without Python's lock
        else:                                      # an old binding: the same loop, holding the lock
            try:
                while f.process_events(self.ctx) >= 0:
                    between(self.ctx)
            except f.Kill:
                pass

    def _run(self, job, timeout=5.0):
        """job() run by the USB thread (between two rounds of events); its result."""
        import threading

        if not self._thread.is_alive():
            return job()
        done = {"event": threading.Event()}
        self._jobs.put((job, done))
        if not done["event"].wait(timeout):
            raise RuntimeError("the Kinect's USB thread did not answer")
        if "error" in done:
            raise done["error"]
        return done.get("result")

    def _on_depth(self, dev, data, timestamp):
        frame = np.array(data, copy=True)
        with self._frames:
            self._depth, self._depth_count = frame, self._depth_count + 1
            self._frames.notify_all()

    def _on_video(self, dev, data, timestamp):
        frame = np.array(data, copy=True)
        with self._frames:
            self._video, self._video_count = frame, self._video_count + 1
            self._frames.notify_all()

    def _wait(self, timeout=1.0):
        """Wait for a colour and a depth frame newer than now (or timeout); True when both came."""
        with self._frames:
            v0, d0 = self._video_count, self._depth_count
            return self._frames.wait_for(lambda: self._video_count > v0 and self._depth_count > d0, timeout)

    # ---- what the rest of the code uses
    def frame(self):
        """A fresh RGB and registered depth snapshot for the calibrated observer."""
        if not self._wait(5.0):
            raise SystemExit("Kinect stopped delivering RGB-D frames. Check power and USB.")
        with self._frames:
            return self._flip(self._video), self._flip(self._depth)

    def video(self, ir=False):
        if ir != self.ir:                          # colour <-> IR: the same camera, restarted in the other mode
            f = self.f

            def switch():
                f.stop_video(self.dev)
                f.set_video_mode(self.dev, f.RESOLUTION_MEDIUM, f.VIDEO_IR_8BIT if ir else f.VIDEO_RGB)
                f.start_video(self.dev)

            self._run(switch)
            with self._frames:
                self._video = None
            self.ir = ir
        self._wait()
        with self._frames:
            return self._flip(self._video)

    def depth(self):
        with self._frames:
            return self._flip(self._depth)

    def _flip(self, frame):
        return frame if frame is None or not self.mirror else np.ascontiguousarray(frame[:, ::-1])

    def set_tilt(self, deg):
        self._run(lambda: self.f.set_tilt_degs(self.dev, float(np.clip(deg, -30, 30))))

    def set_led(self, n):
        self._run(lambda: self.f.set_led(self.dev, int(n)))

    def state(self):
        def read():
            self.f.update_tilt_state(self.dev)
            st = self.f.get_tilt_state(self.dev)
            return self.f.get_tilt_degs(st), self.f.get_mks_accel(st)

        return self._run(read)

    def close(self):
        self._stopping.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
        for stop in (self.f.stop_depth, self.f.stop_video):
            try:
                stop(self.dev)
            except Exception:  # noqa: BLE001, S110 - closing anyway
                pass
        self.f.close_device(self.dev)
        self.f.shutdown(self.ctx)
