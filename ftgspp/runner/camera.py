from dataclasses import replace

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp


def interpolate(first, second, fraction):
    poses = torch.linalg.inv(torch.cat([first.w2c, second.w2c])).cpu().numpy()
    rotations = Rotation.from_matrix(poses[:, :3, :3])
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = Slerp([0, 1], rotations)(fraction).as_matrix()
    pose[:3, 3] = (1 - fraction) * poses[0, :3, 3] + fraction * poses[1, :3, 3]
    w2c = torch.linalg.inv(torch.as_tensor(pose, device=first.w2c.device))[None]
    return replace(first, w2c=w2c)
