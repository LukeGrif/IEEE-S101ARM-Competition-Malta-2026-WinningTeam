"""Tape measurements of the Kinect colour lens in the final game's TABLE frame."""
from dataclasses import MISSING, asdict, dataclass
from math import cos, radians, sin

import numpy as np

from core import config
from core.paths import CALIBRATION

MOUNT_FILE = CALIBRATION / "kinect_mount.yaml"


@dataclass(frozen=True)
class Mount:
    distance_cm: float          # horizontal distance from our origin to the lens plumb point
    height_cm: float            # lens above the common tabletop
    mount_bearing_deg: float = -90.0   # lens location from our origin, positive to operator's right
    yaw_deg: float = 0.0        # optical heading from straight across, positive right
    pitch_down_deg: float = 0.0
    origins_cm: float = 232.0
    opponent_gap_cm: float = 50.0
    roi_front_cm: float = 55.0   # from the opponent midpoint towards our team
    roi_behind_cm: float = 22.0
    roi_side_cm: float = 45.0    # extra reach beyond each opposing shoulder
    roi_below_cm: float = 6.0
    roi_above_cm: float = 65.0

    def __post_init__(self):
        if not all(type(v) in (int, float) and np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Measurements must be finite numbers")
        if self.distance_cm < 0 or min(self.height_cm, self.origins_cm, self.opponent_gap_cm) <= 0:
            raise ValueError("Lens distance must be nonnegative; heights and spacings must be positive")
        if abs(self.pitch_down_deg) > 90:
            raise ValueError("Pitch must be between -90 and +90 degrees")
        if min(self.roi_front_cm, self.roi_behind_cm, self.roi_side_cm, self.roi_below_cm, self.roi_above_cm) < 0:
            raise ValueError("Crop margins must be nonnegative")
        if self.roi_front_cm + self.roi_behind_cm == 0 or self.roi_above_cm + self.roi_below_cm == 0:
            raise ValueError("The crop needs a nonzero depth and height")

    @property
    def lens(self):
        a = radians(self.mount_bearing_deg)
        return np.array([self.distance_cm * cos(a), -self.distance_cm * sin(a), self.height_cm]) / 100

    @property
    def rotation(self):
        """Image-right, image-down and optical-forward in TABLE (+x forward, +y left)."""
        a, p = radians(self.yaw_deg), radians(self.pitch_down_deg)
        horizontal = np.array([cos(a), -sin(a), 0.0])
        right = np.array([-sin(a), -cos(a), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        return np.column_stack((right, -sin(p) * horizontal - cos(p) * up,
                                cos(p) * horizontal - sin(p) * up))

    @property
    def bases(self):
        x, dy = self.origins_cm / 100, self.opponent_gap_cm / 200
        return np.array([[x, dy, 0.0], [x, -dy, 0.0]])

    @property
    def pickup_corners(self):
        """Fixed 10 cm square on the tabletop, centred 10 cm towards us from the taped receiving midpoint."""
        centre = self.bases.mean(axis=0) - [0.10, 0.0, 0.0]
        return centre + np.array([[-.05, -.05, 0], [.05, -.05, 0],
                                  [.05, .05, 0], [-.05, .05, 0]])

    def roi_bounds(self, origin_xy=None):
        """Low and high corners in TABLE metres, relative to the opposing midpoint and tabletop."""
        x, y = self.bases.mean(axis=0)[:2] if origin_xy is None else origin_xy
        half_width = (self.opponent_gap_cm / 2 + self.roi_side_cm) / 100
        return np.array([[x - self.roi_front_cm / 100, y - half_width, -self.roi_below_cm / 100],
                         [x + self.roi_behind_cm / 100, y + half_width, self.roi_above_cm / 100]])

    def project(self, xyz):
        from hardware.kinect import CX, CY, FX, FY

        x, y, z = (np.asarray(xyz) - self.lens) @ self.rotation
        if z <= 0:
            return None
        return np.array([CX + FX * x / z, CY + FY * y / z])

    def save(self, path=MOUNT_FILE):
        config.save(path, asdict(self), comment="Kinect observer. Centimetres and degrees. Positive bearing/yaw = right.")

    @classmethod
    def read(cls, path=MOUNT_FILE):
        data = config.load(path)
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected Kinect measurements")
        try:
            return cls(**data)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc


PROMPTS = {
    "distance_cm": "Horizontal cm from OUR origin to the point directly below the Kinect colour lens",
    "height_cm": "Colour lens height above the table (cm)",
    "mount_bearing_deg": "Direction from our origin to that point (0 forward, -90 towards Pink, +90 towards Blue)",
    "yaw_deg": "Kinect turn from straight across (degrees; + right, - left)",
    "pitch_down_deg": "Lens tilt below horizontal (degrees; + down, - up)",
    "origins_cm": "Distance between the two teams' midpoint origins (cm)",
    "opponent_gap_cm": "Distance between the opposing shoulder pan axes (cm)",
}


ROI_PROMPTS = {
    "roi_front_cm": "From the opposing midpoint TOWARDS our team (cm)",
    "roi_behind_cm": "From the opposing midpoint AWAY from our team (cm)",
    "roi_side_cm": "Extra width beyond EACH opposing shoulder (cm)",
    "roi_below_cm": "Below tabletop (cm)",
    "roi_above_cm": "Above tabletop (cm)",
}


def measurements(old=None, *, roi=False):
    values = asdict(old) if old else {}
    for name, prompt in (ROI_PROMPTS if roi else PROMPTS).items():
        default = values.get(name, getattr(Mount, name, MISSING))
        suffix = "" if default is MISSING else f" [{default:g}]"
        while True:
            answer = input(f"{prompt}{suffix}: ").strip()
            try:
                value = float(answer) if answer else float(default)
                Mount(**{"distance_cm": 0, "height_cm": 1, **values, name: value})
                values[name] = value
                break
            except (ValueError, TypeError):
                print("Enter a valid measurement.")
    return Mount(**values)
