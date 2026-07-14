from typing import List, Optional, Tuple

import numpy as np
import torch

from .gpgait_model import ANGLE_JOINTS, BONE_PARENTS

MIN_SEQUENCE_LEN = 8

_L_SHOULDER, _R_SHOULDER = 5, 6
_L_HIP, _R_HIP = 11, 12


def _normalize_frame(kp: np.ndarray) -> np.ndarray:
    hip_center = (kp[_L_HIP, :2] + kp[_R_HIP, :2]) / 2.0
    shoulder_center = (kp[_L_SHOULDER, :2] + kp[_R_SHOULDER, :2]) / 2.0
    scale = float(np.linalg.norm(shoulder_center - hip_center))
    scale = scale if scale > 1e-3 else 1.0
    return (kp[:, :2] - hip_center) / scale


def _bone_vectors(norm_xy: np.ndarray) -> np.ndarray:
    bones = np.zeros_like(norm_xy)
    for joint, parent in enumerate(BONE_PARENTS):
        if joint != parent:
            bones[joint] = norm_xy[joint] - norm_xy[parent]
    return bones


def _angle_values(norm_xy: np.ndarray) -> np.ndarray:
    angles = np.zeros(len(ANGLE_JOINTS), dtype=np.float32)
    for i, joint in enumerate(ANGLE_JOINTS):
        parent = BONE_PARENTS[joint]
        dx, dy = norm_xy[joint] - norm_xy[parent]
        angles[i] = np.arctan2(dx, -dy) / np.pi
    return angles


def build_sequence_tensors(frames: List[Optional[np.ndarray]]) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    usable = [f for f in frames if f is not None]
    if len(usable) < MIN_SEQUENCE_LEN:
        return None

    pose_seq, bone_seq, angle_seq = [], [], []
    for kp in usable:
        norm_xy = _normalize_frame(kp)
        pose_seq.append(norm_xy)
        bone_seq.append(_bone_vectors(norm_xy))
        angle_seq.append(_angle_values(norm_xy))

    pose_arr = np.stack(pose_seq).astype(np.float32)
    bone_arr = np.stack(bone_seq).astype(np.float32)
    angle_arr = np.stack(angle_seq).astype(np.float32)

    pose_x = torch.from_numpy(pose_arr).permute(2, 0, 1).unsqueeze(0)
    bone_x = torch.from_numpy(bone_arr).permute(2, 0, 1).unsqueeze(0)
    angle_x = torch.from_numpy(angle_arr).unsqueeze(0).unsqueeze(0)
    return pose_x, bone_x, angle_x


def sequence_confidence(frames: List[Optional[np.ndarray]]) -> float:
    total = len(frames)
    if total == 0:
        return 0.0
    usable = [f for f in frames if f is not None]
    if not usable:
        return 0.0
    coverage = len(usable) / total
    mean_visibility = float(np.mean([f[:, 2].mean() for f in usable]))
    return max(0.0, min(1.0, coverage * mean_visibility))
