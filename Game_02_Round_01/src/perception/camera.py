"""The ZED's left camera as a pinhole model in the TABLE frame: pixels <-> points on the table.

    cam = Camera(camera_to_table, camera_intrinsics(zed, cloud))
    cam.project([x, y, z])            # TABLE point -> pixel
    cam.ray_to_plane(u, v, z)         # pixel -> the TABLE point at height z on its ray
"""
import numpy as np


class Camera:
    def __init__(self, T_cam_to_table, K):
        Ti = np.linalg.inv(T_cam_to_table)
        self.R, self.t = Ti[:3, :3], Ti[:3, 3]
        self.K = K
        self.pos = T_cam_to_table[:3, 3]

    def project(self, table_xyz):
        p = np.asarray(table_xyz).reshape(-1, 3) @ self.R.T + self.t
        fx, fy, cx, cy = self.K
        return np.column_stack((fx * p[:, 0] / p[:, 2] + cx, fy * p[:, 1] / p[:, 2] + cy))

    def ray_to_plane(self, u, v, z):
        """Table point where the ray through pixel (u, v) meets the plane Z = z."""
        fx, fy, cx, cy = self.K
        d_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        d = self.R.T @ d_cam
        s = (z - self.pos[2]) / d[2]
        return self.pos + s * d


def intrinsics_from_cloud(cloud_xyz, step=8):
    """fx, fy, cx, cy by fitting u = fx X/Z + cx, v = fy Y/Z + cy to a camera-frame cloud."""
    h, w = cloud_xyz.shape[:2]
    v, u = np.mgrid[0:h:step, 0:w:step]
    xyz = np.asarray(cloud_xyz[::step, ::step], dtype=np.float64)
    ok = np.isfinite(xyz).all(axis=2) & (xyz[..., 2] > 0.1)
    X, Y, Z = xyz[ok, 0], xyz[ok, 1], xyz[ok, 2]
    fx, cx = np.linalg.lstsq(np.column_stack((X / Z, np.ones_like(Z))), u[ok], rcond=None)[0]
    fy, cy = np.linalg.lstsq(np.column_stack((Y / Z, np.ones_like(Z))), v[ok], rcond=None)[0]
    return fx, fy, cx, cy


def camera_intrinsics(zed, cloud_xyz=None):
    """fx, fy, cx, cy of the left ZED camera; falls back to fitting a pinhole model to the cloud."""
    try:
        info = zed.get_camera_information()
        left = getattr(info, "camera_configuration", info).calibration_parameters.left_cam
        return left.fx, left.fy, left.cx, left.cy
    except Exception as error:
        if cloud_xyz is None:
            raise
        print(f"Could not read ZED intrinsics ({error}); estimating them from the point cloud")
        return intrinsics_from_cloud(np.asarray(cloud_xyz)[..., :3])


def resample_outline(polygon, step=1.0):
    """The closed outline with points every `step` pixels along it (YOLO's vertices are unevenly spaced, so
    quantiles of them would weigh the detailed parts more)."""
    poly = np.asarray(polygon, dtype=float).reshape(-1, 2)
    closed = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    length = np.concatenate([[0], np.cumsum(seg)])
    if length[-1] <= 0:
        return poly
    at = np.arange(0, length[-1], step)
    return np.column_stack([np.interp(at, length, closed[:, 0]), np.interp(at, length, closed[:, 1])])
