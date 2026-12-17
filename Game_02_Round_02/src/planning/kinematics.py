"""Forward kinematics of the repo's SO-101 model (models/robot/so101/robot.urdf): where the grasp point and the
gripper are for given joint angles, in the arm's base frame.

    from planning.kinematics import grasp_pose
    xyz, tilt_deg = grasp_pose([0.0, -1.2, 1.4, 0.9, -1.57])   # grasp point [m]; gripper tilt from straight down

One small PyBullet client of its own (DIRECT, no window), shared by the threads under a lock; nothing else in it.
"""
from __future__ import annotations

import math
import threading

import numpy as np

from core.paths import URDF

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
_LOCK = threading.Lock()
_MODEL = {}


def _model():
    import pybullet as p

    if not _MODEL:
        client = p.connect(p.DIRECT)
        body = p.loadURDF(str(URDF), useFixedBase=True, physicsClientId=client)
        infos = [p.getJointInfo(body, i, physicsClientId=client) for i in range(p.getNumJoints(body, physicsClientId=client))]
        _MODEL.update(p=p, client=client, body=body, joint={i[1].decode(): i[0] for i in infos},
                      link={i[12].decode(): i[0] for i in infos})
    return _MODEL


def grasp_pose(q):
    """(grasp point xyz in the arm's base frame [m], the gripper's tilt from pointing straight down [deg]) for the
    5 arm joint angles q [rad]. Tilt 0 = top-down, about 90 = level."""
    with _LOCK:
        m = _model()
        p, c, body = m["p"], m["client"], m["body"]
        for name, value in zip(JOINTS, q):
            p.resetJointState(body, m["joint"][name], float(value), physicsClientId=c)
        grasp = p.getLinkState(body, m["link"]["grasp_center_link"], computeForwardKinematics=True, physicsClientId=c)[4]
        orientation = p.getLinkState(body, m["link"]["gripper_link"], computeForwardKinematics=True,
                                     physicsClientId=c)[5]
    towards_tips = -np.array(p.getMatrixFromQuaternion(orientation)).reshape(3, 3)[:, 2]
    tilt = math.degrees(math.acos(float(np.clip(towards_tips @ [0.0, 0.0, -1.0], -1.0, 1.0))))
    return np.array(grasp), tilt


def grasp_frame(q):
    """(grasp point xyz [m], 3 x 3 rotation of grasp_center_link) in the arm's base frame for the 5 arm joint angles q
    [rad]. With the gripper level and the wrist roll at -90 deg (the home roll): column 0 points across the jaws
    towards the fixed finger, column 1 about up, column 2 along the reach (out of the jaws)."""
    with _LOCK:
        m = _model()
        p, c, body = m["p"], m["client"], m["body"]
        for name, value in zip(JOINTS, q):
            p.resetJointState(body, m["joint"][name], float(value), physicsClientId=c)
        state = p.getLinkState(body, m["link"]["grasp_center_link"], computeForwardKinematics=True, physicsClientId=c)
    return np.array(state[4]), np.array(p.getMatrixFromQuaternion(state[5])).reshape(3, 3)


def position_jacobian(q):
    """3 x 5 Jacobian of the grasp point's position [m/rad] for the 5 arm joints at q (base frame)."""
    with _LOCK:
        m = _model()
        p, c, body = m["p"], m["client"], m["body"]
        for name, value in zip(JOINTS, q):
            p.resetJointState(body, m["joint"][name], float(value), physicsClientId=c)
        movable = [i for i in range(p.getNumJoints(body, physicsClientId=c))
                   if p.getJointInfo(body, i, physicsClientId=c)[2] != p.JOINT_FIXED]
        positions = [p.getJointState(body, i, physicsClientId=c)[0] for i in movable]
        link = m["link"]["grasp_center_link"]
        state = p.getLinkState(body, link, computeForwardKinematics=True, physicsClientId=c)
        linear, _ = p.calculateJacobian(body, link, state[2], positions, [0.0] * len(movable), [0.0] * len(movable),
                                        physicsClientId=c)
    columns = [movable.index(m["joint"][name]) for name in JOINTS]
    return np.asarray(linear)[:, columns]


def reach_frame(xy):
    """Unit vectors (along the reach, across it to the left) at a point xy of the arm's base frame."""
    along = np.asarray(xy[:2], float) / max(float(np.linalg.norm(xy[:2])), 1e-9)
    return along, np.array([-along[1], along[0]])
