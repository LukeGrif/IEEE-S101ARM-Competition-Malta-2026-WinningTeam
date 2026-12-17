"""Visual-only PyBullet scene for tape calibration and the depth observer."""
from itertools import product

import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation

from core import arms, config
from core.paths import CAMERA_CALIBRATION_FILE, OBJECTS_DIR, URDF
from hardware.kinect import CX, CY, FX, FY

W, H = 640, 480


class Scene:
    def __init__(self, mount, gui=True, demo=False, block=0.03):
        self.mount = mount
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        if self.client < 0:
            raise RuntimeError("Could not open PyBullet")
        self.block = block
        self.cubes = []
        self.cube_shape = None
        self.labels = []
        self.demo_fixture = None
        self.demo_supply_block = None
        self.cloud_id = -1
        self.crop_bounds = None
        self.crop_lines = []
        try:
            self._build(gui, demo, block)
        except BaseException:
            self.close()
            raise

    def _build(self, gui, demo, block):
        m, c = self.mount, self.client
        span = m.origins_cm / 100
        if gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=c)
            p.resetDebugVisualizerCamera(max(span * 1.4, 1.3), 35, -43, [span / 2, 0, 0], physicsClientId=c)
        width = max(0.65, m.opponent_gap_cm / 200 + 0.35)
        self.box([span / 2 + .22, width, .015], [span / 2, 0, -.015], [.7, .68, .64, 1])
        for name, rgba in (("follower_pink", [1, .48, .68, 1]), ("follower_blue", [.3, .55, 1, 1])):
            b = arms.base(name)
            self.arm([b["x"], b["y"], b["z"]], [b["roll_deg"], b["pitch_deg"], b["yaw_deg"]], rgba)
        self.opposing = [self.arm(base, [0, 0, 180], [.27, .27, .29, 1]) for base in m.bases]
        self.jaw_ids = []
        for body in self.opposing:
            links = [i for i in range(p.getNumJoints(body, physicsClientId=c))
                     if p.getJointInfo(body, i, physicsClientId=c)[12] in
                     (b"gripper_link", b"moving_jaw_so101_v1_link")]
            self.jaw_ids.append([body + ((i+1) << 24) for i in links])
        for x, label in ((0, "Our origin"), (span, "Opposite origin")):
            p.addUserDebugLine([x, -.05, .002], [x, .05, .002], [1, .75, 0], 3, physicsClientId=c)
            p.addUserDebugLine([x-.05, 0, .002], [x+.05, 0, .002], [1, .75, 0], 3, physicsClientId=c)
            self.label(label, [x, 0, .015])
        corners = m.pickup_corners + [0, 0, .002]
        for start, end in zip(corners, np.roll(corners, -1, axis=0)):
            p.addUserDebugLine(start, end, [1, .5, .05], 3, physicsClientId=c)
        self.label("Pickup 10 x 10 cm", corners[2])
        self.kinect = self.camera("kinect360", m.lens, m.rotation)
        self.label(f"Kinect  yaw {m.yaw_deg:+g} deg", m.lens + [0, 0, .10])
        zed = config.load(CAMERA_CALIBRATION_FILE, {}, required=False).get("camera_to_table")
        if zed is not None:
            t = np.asarray(zed, dtype=float)
            self.camera("zed2i", t[:3, 3], t[:3, :3])
            self.label("ZED", t[:3, 3] + [0, 0, .06])
        else:
            print("ZED pose unavailable in camera.yaml")
        depth = max(.2, float((m.bases.mean(axis=0) - m.lens) @ m.rotation[:, 2]))
        corners = [m.lens + m.rotation @ (depth * np.array([(u-CX)/FX, (v-CY)/FY, 1]))
                   for u, v in ((0, 0), (W-1, 0), (W-1, H-1), (0, H-1))]
        for i, corner in enumerate(corners):
            for start in (m.lens, corners[i-1]):
                p.addUserDebugLine(start, corner, [0, .55, .72], 1, physicsClientId=c)
        self.show_crop(m.roi_bounds())
        if demo:
            self.demo_fixture = self.box([block / 2, block / 2, 3 * block], [span - .35, 0, 3 * block], [.9, .04, .04, 1])
            pickup = m.pickup_corners.mean(axis=0) + [0, 0, block / 2]
            self.demo_supply_block = self.box([block / 2] * 3, pickup, [.08, .09, .95, 1])

    def label(self, text, xyz):
        return p.addUserDebugText(text, xyz, [.15, .16, .18], 1.1, physicsClientId=self.client)

    def camera(self, name, xyz, rotation):
        return p.loadURDF(str(OBJECTS_DIR / (name + ".urdf")), xyz, Rotation.from_matrix(rotation).as_quat(),
                          useFixedBase=True, physicsClientId=self.client)

    def arm(self, xyz, angles, rgba):
        c = self.client
        model = URDF.with_name("robot_light.urdf")
        body = p.loadURDF(str(model), xyz, p.getQuaternionFromEuler(np.radians(angles)), useFixedBase=True,
                          physicsClientId=c)
        joints = dict(zip(arms.ARM_JOINTS, np.radians(arms.HOME_DEG)))
        for i in range(-1, p.getNumJoints(body, physicsClientId=c)):
            p.changeVisualShape(body, i, rgbaColor=rgba, physicsClientId=c)
            if i >= 0:
                info = p.getJointInfo(body, i, physicsClientId=c)
                name = info[1].decode()
                if name in joints or name == "gripper":
                    angle = joints.get(name, info[8] + arms.HOME_GRIPPER / 100 * (info[9] - info[8]))
                    p.resetJointState(body, i, angle, physicsClientId=c)
        return body

    def box(self, half, xyz, rgba):
        shape = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba, physicsClientId=self.client)
        return p.createMultiBody(0, -1, shape, xyz, physicsClientId=self.client)

    def show_crop(self, bounds):
        """Outline the active TABLE crop in green, including when no depth is visible."""
        if np.array_equal(self.crop_bounds, bounds):
            return
        for line in self.crop_lines:
            if line >= 0:
                p.removeUserDebugItem(line, physicsClientId=self.client)
        self.crop_lines.clear()
        self.crop_bounds = np.array(bounds, copy=True)
        low, high = bounds
        for corner in product((0, 1), repeat=3):
            start = np.where(corner, high, low)
            for axis in range(3):
                if corner[axis] == 0:
                    end = start.copy()
                    end[axis] = high[axis]
                    self.crop_lines.append(p.addUserDebugLine(start, end, [.1, .8, .28], 2, physicsClientId=self.client))

    def show_cloud(self, xyz, rgb):
        """Replace the current registered RGB-D points in the orbitable scene."""
        if len(xyz):
            self.cloud_id = p.addUserDebugPoints(xyz, rgb, pointSize=3, replaceItemUniqueId=self.cloud_id,
                                                 physicsClientId=self.client)
        elif self.cloud_id >= 0:
            p.removeUserDebugItem(self.cloud_id, physicsClientId=self.client)
            self.cloud_id = -1

    def show_towers(self, towers, xy_labels=None):
        """Rebuild each visible stack from its TABLE centre, observed height and colour."""
        c, size = self.client, self.block
        colours = {"red": [.92, .10, .08, 1], "blue": [.10, .30, .95, 1]}
        used = 0
        for index, (centre, height, colour) in enumerate(towers):
            n = max(1, round(height / size))
            # Mixed stacks have a measured silhouette but no per-block colour observations.
            rgba = colours.get(colour, [.61, .59, .64, 1])
            for layer in range(n):
                if used == len(self.cubes):
                    if self.cube_shape is None:
                        self.cube_shape = p.createVisualShape(p.GEOM_BOX, halfExtents=[size/2, size/2, size*.48],
                                                              physicsClientId=c)
                    self.cubes.append(p.createMultiBody(0, -1, self.cube_shape, physicsClientId=c))
                body = self.cubes[used]
                p.resetBasePositionAndOrientation(body, [*centre[:2], (layer+.5)*size], [0, 0, 0, 1], physicsClientId=c)
                p.changeVisualShape(body, -1, rgbaColor=rgba, physicsClientId=c)
                used += 1
            if index == len(self.labels):
                self.labels.append(-1)
            xy = f"{xy_labels[index]} | " if xy_labels is not None else ""
            self.labels[index] = p.addUserDebugText(f"{xy}{height*100:.1f} cm high, ~{n} blocks",
                                                    [*centre[:2], n*size+.025], [.1, .1, .1], 1.1,
                                                    replaceItemUniqueId=self.labels[index], physicsClientId=c)
        for body in self.cubes[used:]:
            p.resetBasePositionAndOrientation(body, [0, 0, -5], [0, 0, 0, 1], physicsClientId=c)
        while len(self.labels) > len(towers):
            p.removeUserDebugItem(self.labels.pop(), physicsClientId=c)

    def demo_frame(self):
        """Capture the synthetic input once, then remove its fixture from the reconstruction scene."""
        frame = self.frame()
        p.removeBody(self.demo_fixture, physicsClientId=self.client)
        p.removeBody(self.demo_supply_block, physicsClientId=self.client)
        self.demo_fixture = None
        self.demo_supply_block = None
        return frame

    def model_view(self):
        """RGB and visible model pixel masks from the calibrated Kinect optical frame."""
        rgb, _, seg = self._render()
        jaws = [np.isin(seg, ids) for ids in self.jaw_ids]
        stacks = np.isin(seg, self.cubes)  # all cubes are single-link bodies
        return rgb, jaws, stacks

    def frame(self):
        """A registered colour/depth pair rendered from the entered optical pose for the demo."""
        rgb, depth, _ = self._render()
        return rgb, depth

    def gripper_references(self):
        """Visible home-pose gripper silhouettes and their optical depths, one per opposing SO-101."""
        _, depth, seg = self._render()
        refs = []
        for ids in self.jaw_ids:
            mask = np.isin(seg, ids)
            ys, xs = np.nonzero(mask)
            if len(xs) < 12:
                refs.append(None)
                continue
            x, y = max(0, xs.min()-3), max(0, ys.min()-3)
            xx, yy = min(W, xs.max()+4), min(H, ys.max()+4)
            refs.append(((x, y, xx-x, yy-y), mask[y:yy, x:xx], depth[y:yy, x:xx]))
        return refs

    def _render(self):
        near, far = .10, max(5., self.mount.origins_cm / 100 + 2.)
        pos, rot = self.mount.lens, self.mount.rotation
        view = p.computeViewMatrix(pos, pos + rot[:, 2], -rot[:, 1])
        proj = p.computeProjectionMatrix(-near*(CX+.5)/FX, near*(W-.5-CX)/FX,
                                         -near*(H-.5-CY)/FY, near*(CY+.5)/FY, near, far)
        _, _, rgba, buf, seg = p.getCameraImage(W, H, view, proj, renderer=p.ER_TINY_RENDERER,
                                                 flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
                                                 physicsClientId=self.client)
        buf = np.asarray(buf).reshape(H, W)
        depth = np.where(buf < .99999, near*far / (far - (far-near)*buf) * 1000, 0)
        rgb = np.asarray(rgba, np.uint8).reshape(H, W, 4)[:, :, :3].copy()
        return rgb, depth.round().astype(np.uint16), np.asarray(seg).reshape(H, W)

    def close(self):
        if p.isConnected(self.client):
            p.disconnect(self.client)
