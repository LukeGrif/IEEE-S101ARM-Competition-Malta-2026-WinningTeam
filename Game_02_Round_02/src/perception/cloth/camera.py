"""Pictures for the cloth perception: the ZED live (image and depth cloud), or frames saved before.

    with Zed(args) as cam:
        image, cloud = cam.grab()                  # BGR, H x W x 3 [m] in the left camera's frame (or None)
        image, _ = cam.grab(depth=False)           # the picture only: no depth computed (the video between looks)
        cam.intrinsics()                           # fx, fy, cx, cy of the left camera
    save_frame(path, image, cloud)                 # outputs/cloth_frames/<time>.npz (+ .jpg to look at)
    image, cloud = load_frame(path)                # a .npz, or any picture (.jpg / .png: no depth)

The ZED is opened the way perception/live.py opens it (same resolution, depth mode and coordinate units), without
YOLO. Its automatic exposure and white balance can be left on: the perception learns the table's colour in every
picture. A side-by-side stereo picture (twice as wide as high x 16/9) is cut to its left half.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from core.paths import OUTPUTS

FRAMES = OUTPUTS / "cloth_frames"


class Zed:
    def __init__(self, args):
        import pyzed.sl as sl

        self.sl = sl
        init = sl.InitParameters()
        init.camera_resolution = getattr(sl.RESOLUTION, getattr(args, "resolution", "HD720"))
        init.camera_fps = int(getattr(args, "fps", 30))
        init.depth_mode = getattr(sl.DEPTH_MODE, getattr(args, "depth_mode", "NEURAL"))
        init.coordinate_units = sl.UNIT.METER
        init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
        serial = getattr(args, "serial", None)
        if serial is not None:
            init.set_from_serial_number(int(serial))
        self.zed = sl.Camera()
        status = self.zed.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            raise SystemExit(f"could not open the ZED: {status}")
        self.image, self.cloud = sl.Mat(), sl.Mat()
        self.runtime = sl.RuntimeParameters()

    def grab(self, depth=True):
        """(image BGR, cloud H x W x 3 [m] or None). depth=False: the picture only, and the ZED skips computing the
        depth for this frame (NEURAL depth is what limits the frame rate): the live view asks for depth only for
        the frames it looks at."""
        sl = self.sl
        if hasattr(self.runtime, "enable_depth"):
            self.runtime.enable_depth = bool(depth)
        if self.zed.grab(self.runtime) != sl.ERROR_CODE.SUCCESS:
            return None, None
        self.zed.retrieve_image(self.image, sl.VIEW.LEFT)
        image = cv2.cvtColor(self.image.get_data(), cv2.COLOR_BGRA2BGR)
        if not depth:
            return image, None
        self.zed.retrieve_measure(self.cloud, sl.MEASURE.XYZRGBA)
        cloud = np.array(self.cloud.get_data()[..., :3], dtype=np.float32)
        return image, cloud

    def intrinsics(self):
        """fx, fy, cx, cy of the left camera (for drawing the arms: perception/arm_model.py)."""
        info = self.zed.get_camera_information()
        left = getattr(info, "camera_configuration", info).calibration_parameters.left_cam
        return left.fx, left.fy, left.cx, left.cy

    def close(self):
        self.zed.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def left_half(image):
    """A side-by-side stereo picture's left half (a picture over 3 times as wide as high); else the picture."""
    h, w = image.shape[:2]
    return image[:, : w // 2] if w > 3 * h else image


def save_frame(image, cloud=None, name=None, folder=FRAMES):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = name or time.strftime("%Y%m%d_%H%M%S")
    path = folder / f"{name}.npz"
    np.savez_compressed(path, image=image, cloud=np.zeros((0,)) if cloud is None else cloud.astype(np.float32))
    cv2.imwrite(str(path.with_suffix(".jpg")), image)
    return path


def load_frame(path):
    """(image BGR, cloud or None) from a saved .npz or a picture."""
    path = Path(path)
    if path.suffix == ".npz":
        data = np.load(path)
        cloud = data["cloud"]
        return data["image"], (cloud if cloud.size else None)
    image = cv2.imread(str(path))
    if image is None:
        raise SystemExit(f"cannot read {path}")
    return left_half(image), None
