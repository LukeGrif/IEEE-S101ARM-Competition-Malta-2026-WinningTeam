"""Registered 640x480 RGB-D capture for the Kinect v1 observer."""
import ctypes as ct
from contextlib import ExitStack
from ctypes.util import find_library
import multiprocessing
import sys
import time

import numpy as np

_DIMS = (480, 640)
_USB_HINT = "Check the Kinect's mains adapter and USB cable, and close other Kinect programs."


class FrameMode(ct.Structure):
    # freenect_frame_mode, passed and returned by value (libfreenect.h).
    _fields_ = [("reserved", ct.c_uint32), ("resolution", ct.c_int), ("format", ct.c_int32),
                ("bytes", ct.c_int32), ("width", ct.c_int16), ("height", ct.c_int16),
                ("data_bits", ct.c_int8), ("padding_bits", ct.c_int8), ("fps", ct.c_int8),
                ("valid", ct.c_int8)]


class Timeval(ct.Structure):
    _fields_ = [("seconds", ct.c_long), ("microseconds", ct.c_long)]


FrameCallback = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_void_p, ct.c_uint32)


def _driver(library):
    lib = ct.CDLL(library)
    ptr = ct.c_void_p
    integer = ct.c_int
    signatures = {
        "init": (integer, [ct.POINTER(ptr), ptr]),
        "shutdown": (integer, [ptr]),
        "select_subdevices": (None, [ptr, integer]),
        "num_devices": (integer, [ptr]),
        "open_device": (integer, [ptr, ct.POINTER(ptr), integer]),
        "close_device": (integer, [ptr]),
        "process_events_timeout": (integer, [ptr, ct.POINTER(Timeval)]),
    }
    for kind in ("video", "depth"):
        signatures[f"find_{kind}_mode"] = (FrameMode, [integer, integer])
        signatures[f"set_{kind}_mode"] = (integer, [ptr, FrameMode])
        signatures[f"set_{kind}_callback"] = (None, [ptr, FrameCallback])
        signatures[f"start_{kind}"] = (integer, [ptr])
        signatures[f"stop_{kind}"] = (integer, [ptr])
    for name, (result, arguments) in signatures.items():
        func = getattr(lib, "freenect_" + name)
        func.restype, func.argtypes = result, arguments
    return lib


def _check(status, operation):
    if status < 0:
        raise RuntimeError(f"Kinect {operation} failed ({status}). {_USB_HINT}")


def _receiver(frames, key, element, shape):
    @FrameCallback
    def receive(device, data, timestamp):
        # Copy while the driver owns this buffer. It can recycle it on the next USB event.
        if data:
            frames[key] = np.ctypeslib.as_array(ct.cast(data, ct.POINTER(element)), shape=shape).copy()
    return receive


def _capture(conn, library):
    lib = _driver(library)
    ctx, dev = ct.c_void_p(), ct.c_void_p()
    frames = {}
    video = _receiver(frames, "colour", ct.c_uint8, (*_DIMS, 3))
    depth = _receiver(frames, "depth", ct.c_uint16, _DIMS)
    with ExitStack() as cleanup:
        _check(lib.freenect_init(ct.byref(ctx), None), "USB initialisation")
        cleanup.callback(lib.freenect_shutdown, ctx)
        lib.freenect_select_subdevices(ctx, 2)  # FREENECT_DEVICE_CAMERA; the observer needs no tilt/LED/audio
        count = lib.freenect_num_devices(ctx)
        _check(count, "camera enumeration")
        if count == 0:
            raise RuntimeError("libfreenect sees no Kinect cameras. " + _USB_HINT)
        _check(lib.freenect_open_device(ctx, ct.byref(dev), 0), f"open camera 0 of {count}")
        cleanup.callback(lib.freenect_close_device, dev)
        for kind, fmt, size, callback in (("depth", 4, 640*480*2, depth), ("video", 0, 640*480*3, video)):
            # Medium resolution, FREENECT_DEPTH_REGISTERED (mm) and FREENECT_VIDEO_RGB.
            mode = getattr(lib, f"freenect_find_{kind}_mode")(1, fmt)
            if not mode.valid or (mode.width, mode.height, mode.bytes) != (640, 480, size):
                raise RuntimeError(f"Kinect does not support the required registered RGB-D {kind} mode")
            _check(getattr(lib, f"freenect_set_{kind}_mode")(dev, mode), f"set {kind} mode")
            getattr(lib, f"freenect_set_{kind}_callback")(dev, callback)
        for kind in ("depth", "video"):
            _check(getattr(lib, f"freenect_start_{kind}")(dev), f"start {kind}")
            cleanup.callback(getattr(lib, f"freenect_stop_{kind}"), dev)
        requested_at = None
        while True:
            if conn.poll():
                if not conn.recv():
                    return
                frames.clear()  # wait for both streams after this request
                requested_at = time.monotonic()
            timeout = Timeval(0, 20000)
            _check(lib.freenect_process_events_timeout(ctx, ct.byref(timeout)), "USB event processing")
            if requested_at is None:
                continue
            if len(frames) == 2:
                conn.send((frames["colour"], frames["depth"]))
                requested_at = None
            elif time.monotonic() - requested_at > 4.5:
                missing = " and ".join(k for k in ("colour", "depth") if k not in frames)
                raise RuntimeError(f"Kinect opened, but no fresh {missing} callback. " + _USB_HINT)


def _native_capture(conn, library):
    try:
        _capture(conn, library)
    except (OSError, RuntimeError, AttributeError) as error:
        try:
            conn.send(str(error))
        except OSError:
            pass
    except EOFError:
        pass
    finally:
        conn.close()


class NativeRGBD:
    def __init__(self, library):
        ctx = multiprocessing.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.timeout = 15.0  # first open includes worker startup and device initialisation
        self.process = ctx.Process(target=_native_capture, args=(child, library), daemon=True)
        try:
            self.process.start()
        finally:
            child.close()

    def frame(self):
        try:
            self.conn.send(True)
            if not self.conn.poll(self.timeout):
                raise SystemExit(f"Kinect callback worker timed out after {self.timeout:g} seconds. {_USB_HINT}")
            response = self.conn.recv()
        except (OSError, EOFError) as error:
            raise SystemExit(f"The Kinect capture process stopped. {_USB_HINT}") from error
        if isinstance(response, str):
            raise SystemExit(response)
        self.timeout = 6.0
        return response

    def close(self):
        try:
            if self.process.is_alive():
                self.conn.send(False)
        except OSError:
            pass
        finally:
            self.conn.close()
        self.process.join(timeout=1.0)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1.0)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()


def open_rgbd():
    """Prefer the callback driver when its Python module supports registered depth."""
    try:
        import freenect
    except ImportError:
        freenect = None
    if freenect is not None and hasattr(freenect, "DEPTH_REGISTERED"):
        from hardware.kinect import Kinect
        print("Kinect capture: Python freenect", flush=True)
        return Kinect(mirror=False)

    library = find_library("freenect")
    if not library and sys.platform == "win32":
        library = find_library("libfreenect")
    if not library:
        if sys.platform == "win32":
            hint = ("Windows could not find the Kinect v1 OpenKinect library. Add the folder containing "
                    "freenect.dll (or libfreenect.dll) and its dependencies to this PowerShell session's PATH.")
        elif sys.platform.startswith("linux"):
            hint = "Kinect v1 library missing. On Ubuntu run: sudo apt install freenect"
        else:
            hint = "Kinect v1 library missing. Install OpenKinect libfreenect for this platform."
        raise SystemExit(f"{hint}\nUSB detection has not run yet. Use --demo to view simulated frames.")
    print(f"Kinect capture: native callbacks ({library}, camera only)", flush=True)
    return NativeRGBD(library)
