"""The arms in the camera picture, from their joint angles: what the cloth perception must not take for a cloth (the
pink follower is as pink as a cloth) and where a cloth is hidden rather than missing.

    model = ArmModel(settings)                                  # the URDF's meshes, the camera calibration
    mask = model.mask({"follower_pink": (q, gripper)}, image.shape)   # bool H x W: True where an arm is
    feed = JointFeed(["follower_pink", "follower_blue"], teleop=True); feed.start(); feed.joints()

Every link's mesh (models/robot/so101/robot.urdf, the visual STLs) is placed by forward kinematics (PyBullet, no
window) at the arm's joint angles [rad], moved into the TABLE frame by the arm's base (config/arms.yaml), projected
through the camera calibration (config/calibration/camera.yaml camera_to_table) and the ZED's intrinsics, and filled
as the convex hull of each mesh's points. The mask is then grown by arms.margin_px (calibration error, the arm's
cables, motion between the joints' reading and the picture).

JointFeed reads the followers in a background thread: on their own (connect_robot: the arms hold their pose), or
driven by their leaders (config/arms.yaml teleop pairs): then this program is the teleop, so the arms can handle the
cloths while the perception watches. A serial port is open in one program only: do not run 03_teleop.py beside it.
"""
from __future__ import annotations

import math
import threading
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np


ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
VOXEL = 0.006                     # mesh points kept on a grid this fine [m]: a few hundred per mesh
JAW_RANGE = (-0.174533, 1.74533)  # the URDF's gripper joint limits [rad]: gripper 0 (closed) .. 100 (open)


def _rpy_matrix(rpy):
    r, p, y = rpy
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx
