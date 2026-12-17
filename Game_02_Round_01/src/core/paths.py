"""Every fixed path of the game, in one place. Import these instead of building paths from __file__.

    from core.paths import ROOT, CONFIG, CALIBRATION, URDF
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]            # Game_02_Round_01/

# Configuration (YAML, read through core/config.py)
CONFIG = ROOT / "config"
ARMS_FILE = CONFIG / "arms.yaml"
RICE_POUR_FILE = CONFIG / "rice_pour.yaml"            # the game's settings
POSES_FILE = CONFIG / "rice_pour_positions.yaml"      # the pour poses recorded by pose_pink.py / pose_blue.py
CALIBRATE_FILE = CONFIG / "calibrate.yaml"            # calibrate.py's settings (the taped area)
# ONE calibration for every game: <repo>/calibration/ (the camera, each arm's motors, joint offsets and gripper, where
# the arms stand: bases.yaml). Written by <repo>/calibration/calibrate.py.
CALIBRATION = ROOT.parent / "calibration" if (ROOT.parent / "calibration").is_dir() else CONFIG / "calibration"
BASES_FILE = CALIBRATION / "bases.yaml"               # where each follower stands (over config/arms.yaml's base)
CAMERA_CALIBRATION_FILE = CALIBRATION / "camera.yaml"  # written by calibrate.py


def arm_calibration_dir(arm: str) -> Path:
    """<repo>/calibration/<arm>/: that arm's motor calibration (motors.yaml), fine joint offsets, gripper."""
    return CALIBRATION / arm


# Models: the bowl / cup YOLO weights, the object meshes, the robot description
MODELS = ROOT / "models"
OBJECTS_DIR = MODELS / "objects"
URDF = MODELS / "robot" / "so101" / "robot.urdf"

# Run outputs (pictures, logs); not tracked
OUTPUTS = ROOT / "outputs"
