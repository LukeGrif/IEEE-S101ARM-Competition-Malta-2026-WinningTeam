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

from core.paths import URDF

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
VOXEL = 0.006                     # mesh points kept on a grid this fine [m]: a few hundred per mesh
JAW_RANGE = (-0.174533, 1.74533)  # the URDF's gripper joint limits [rad]: gripper 0 (closed) .. 100 (open)


def _rpy_matrix(rpy):
    r, p, y = rpy
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _mesh_points(path):
    from hardware.gripper import _stl_vertices

    v = _stl_vertices(path)
    keys = np.unique(np.floor(v / VOXEL).astype(np.int64), axis=0, return_index=True)[1]
    return v[np.sort(keys)]


def link_meshes(urdf=URDF):
    """{link name: [points (n x 3) in the link's frame [m]]}: every visual mesh of the URDF, thinned to VOXEL."""
    root = ET.parse(urdf).getroot()
    out = {}
    for link in root.findall("link"):
        parts = []
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            origin = visual.find("origin")
            xyz = np.array([float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()])
            rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
            scale = np.array([float(v) for v in mesh.get("scale", "1 1 1").split()])
            pts = _mesh_points(urdf.parent / mesh.get("filename")) * scale
            parts.append(pts @ _rpy_matrix(rpy).T + xyz)
        if parts:
            out[link.get("name")] = parts
    return out


class ArmModel:
    """The arms' silhouettes in the picture for given joint angles."""

    def __init__(self, s, intrinsics=None, camera_to_table=None):
        import pybullet as p

        from core import arms as arm_config

        cfg = s.get("arms", {})
        self.margin_px = int(cfg.get("margin_px", 14))
        self.p = p
        self.client = p.connect(p.DIRECT)
        self.body = p.loadURDF(str(URDF), useFixedBase=True, physicsClientId=self.client)
        infos = [p.getJointInfo(self.body, i, physicsClientId=self.client)
                 for i in range(p.getNumJoints(self.body, physicsClientId=self.client))]
        self.joint = {i[1].decode(): i[0] for i in infos}
        self.link = {i[12].decode(): i[0] for i in infos}
        self.meshes = link_meshes()
        self.table_to_base = {name: arm_config.arm_from_table(name) for name in arm_config.followers()}
        if camera_to_table is None:
            from calibration.camera import camera_to_table as load_camera

            camera_to_table = load_camera()
        self.camera_to_table = None if camera_to_table is None else np.asarray(camera_to_table, float)
        self.intrinsics = intrinsics
        self.lock = threading.Lock()

    @property
    def ready(self):
        return self.camera_to_table is not None and self.intrinsics is not None

    def points_table(self, arm, q, gripper=100.0):
        """[points (n x 3) in the TABLE frame]: every mesh of `arm` at joint angles q (5, rad) and gripper (0-100)."""
        p, c, body = self.p, self.client, self.body
        jaw = JAW_RANGE[0] + (JAW_RANGE[1] - JAW_RANGE[0]) * float(np.clip(gripper, 0.0, 100.0)) / 100.0
        base_from_table = self.table_to_base[arm]
        table_from_base = np.linalg.inv(base_from_table)
        out = []
        with self.lock:
            for name, value in zip(ARM_JOINTS, q):
                p.resetJointState(body, self.joint[name], float(value), physicsClientId=c)
            p.resetJointState(body, self.joint["gripper"], jaw, physicsClientId=c)
            for link, parts in self.meshes.items():
                if link == "world":
                    continue
                state = p.getLinkState(body, self.link[link], computeForwardKinematics=True, physicsClientId=c)
                R = np.array(p.getMatrixFromQuaternion(state[5])).reshape(3, 3)
                t = np.array(state[4])
                for pts in parts:
                    base = pts @ R.T + t
                    out.append(base @ table_from_base[:3, :3].T + table_from_base[:3, 3])
        return out

    def project(self, table_xyz):
        """TABLE points (n x 3) -> pixels (n x 2) and their depth along the camera's axis [m]."""
        cam_from_table = np.linalg.inv(self.camera_to_table)
        cam = table_xyz @ cam_from_table[:3, :3].T + cam_from_table[:3, 3]
        fx, fy, cx, cy = self.intrinsics
        z = np.maximum(cam[:, 2], 1e-3)
        return np.column_stack([fx * cam[:, 0] / z + cx, fy * cam[:, 1] / z + cy]), cam[:, 2]

    def mask(self, joints, shape):
        """bool H x W: the arms in `joints` ({arm: (q 5 rad, gripper 0-100)}), grown by margin_px; None when the
        camera calibration or the intrinsics are missing."""
        if not self.ready:
            return None
        h, w = shape[:2]
        out = np.zeros((h, w), np.uint8)
        for arm, (q, gripper) in (joints or {}).items():
            if arm not in self.table_to_base or q is None:
                continue
            for pts in self.points_table(arm, q, gripper):
                px, z = self.project(pts)
                px = px[z > 0.02]
                if len(px) < 3:
                    continue
                hull = cv2.convexHull(np.clip(px, -4 * w, 5 * w).astype(np.float32)).astype(np.int32)
                cv2.fillConvexPoly(out, hull, 1)
        if self.margin_px > 0:
            k = 2 * self.margin_px + 1
            out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        return out.astype(bool)
