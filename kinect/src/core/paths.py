"""Every fixed path in the project, in one place. Import these instead of building paths from __file__.

    from core.paths import ROOT, CONFIG, CALIBRATION, URDF
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]            # this folder (kinect/)

# Configuration (YAML, read through core/config.py)
CONFIG = ROOT / "config"
ARMS_FILE = CONFIG / "arms.yaml"
PERCEPTION_FILE = CONFIG / "perception.yaml"
GRASPING_FILE = CONFIG / "grasping.yaml"
DASHBOARD_FILE = CONFIG / "dashboard.yaml"
GAMES_CONFIG = CONFIG / "games"
# ONE calibration for every game: <repo>/calibration/ (the camera, each arm's motors, joint offsets and gripper, where
# the arms stand: bases.yaml). Written by <repo>/calibration/calibrate.py.
CALIBRATION = ROOT.parent / "calibration" if (ROOT.parent / "calibration").is_dir() else CONFIG / "calibration"
BASES_FILE = CALIBRATION / "bases.yaml"               # where each follower stands (over config/arms.yaml's base)
CAMERA_CALIBRATION_FILE = CALIBRATION / "camera.yaml"
CAMERA_TRANSFORM_FILE = CALIBRATION / "camera_transform.npy"   # derived from camera.yaml, never edited by hand
COLOURS_CALIBRATION_FILE = CALIBRATION / "colours.yaml"


def arm_calibration_dir(arm: str) -> Path:
    """<repo>/calibration/<arm>/: that arm's motor calibration (motors.yaml), fine joint offsets, gripper."""
    return CALIBRATION / arm


# Models: object meshes, the robot description, trained YOLO weights
MODELS = ROOT / "models"
OBJECTS_DIR = MODELS / "objects"
URDF = MODELS / "robot" / "so101" / "robot.urdf"
YOLO_DIR = MODELS / "yolo"
YOLO_RUNS = ROOT / "runs" / "segment"                 # where `ultralytics` training writes its runs

# Run outputs (pictures, logs); not tracked
OUTPUTS = ROOT / "outputs"
