"""Fit the STL model clouds to a segmented ZED point cloud with ICP.

ICP (iterative closest point) alternates two steps until it converges:
  1. pair every point with its nearest neighbour in the other cloud;
  2. solve for the rigid transform that best aligns those pairs.

Two ICP variants:
  "4dof" (default) - the object rests on the table, so only X, Y, yaw (rotation about the
          vertical) and optionally Z are solved for (closed-form 2D Procrustes). The model
          base is locked to the local table plane unless lock_z=False. Robust: the model
          cannot tip over to chase noise.
  "6dof" - standard rigid ICP (Kabsch / SVD): full 3D rotation and translation. The model
          may tilt; useful to see how far the data is from the "flat on the table" pose.

For each candidate (size x resting pose) ICP runs from several yaw starts and the best
result is kept.

Partial views: the camera only sees the faces turned towards it, so at every iteration the
model is reduced to its *visible* points (normal facing the camera; exact for convex shapes).
Matching is symmetric: data -> visible model AND visible model -> data. The second term is
what tells small from large: a big model has visible surface where there is no data.

Distance modes:
  "3d"  - full XYZ distances.
  "2d"  - top-down: distances in XY only (4-DoF ICP only). Use when depth is unreliable
          (dark / blue objects come out much flatter than they are in the ZED cloud).
"""

from dataclasses import dataclass

import numpy as np

try:
    from scipy.spatial import cKDTree
except ImportError:  # small brute-force fallback
    cKDTree = None


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
