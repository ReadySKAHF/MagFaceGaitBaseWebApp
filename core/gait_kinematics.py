from typing import List, Optional, Tuple

import numpy as np

L_HIP, R_HIP = 11, 12
L_SHOULDER, R_SHOULDER = 5, 6
L_ANKLE, R_ANKLE = 15, 16
MIN_VISIBILITY = 0.3
MIN_SAMPLES = 6

FEATURE_NAMES = ('speed', 'cadence', 'stride_length', 'symmetry')


def _body_scale(kp: np.ndarray) -> float:
    shoulder = (kp[L_SHOULDER, :2] + kp[R_SHOULDER, :2]) / 2.0
    hip = (kp[L_HIP, :2] + kp[R_HIP, :2]) / 2.0
    scale = float(np.linalg.norm(shoulder - hip))
    return scale if scale > 1e-3 else 1.0


def extract_kinematics(samples: List[Tuple[float, np.ndarray]]) -> Optional[dict]:
    valid = [
        (t, kp) for t, kp in samples
        if kp[L_HIP, 2] >= MIN_VISIBILITY and kp[R_HIP, 2] >= MIN_VISIBILITY
        and kp[L_ANKLE, 2] >= MIN_VISIBILITY and kp[R_ANKLE, 2] >= MIN_VISIBILITY
    ]
    if len(valid) < MIN_SAMPLES:
        return None

    times = np.array([t for t, _ in valid])
    scale = float(np.mean([_body_scale(kp) for _, kp in valid]))
    hips = np.array([(kp[L_HIP, :2] + kp[R_HIP, :2]) / 2.0 for _, kp in valid])
    ankle_diff_x = np.array([(kp[L_ANKLE, 0] - kp[R_ANKLE, 0]) / scale for _, kp in valid])

    duration = max(float(times[-1] - times[0]), 1e-3)
    speed = float(np.linalg.norm(hips[-1] - hips[0]) / scale / duration)

    sign = np.sign(ankle_diff_x)
    sign[sign == 0] = 1
    crossings = int(np.sum(sign[1:] != sign[:-1]))
    cadence = crossings / duration * 60.0

    stride_length = float(np.mean(np.abs(ankle_diff_x)))

    left_ahead_ratio = float(np.mean(sign > 0))
    symmetry = 1.0 - abs(left_ahead_ratio - 0.5) * 2.0

    return {
        'speed': round(speed, 4),
        'cadence': round(cadence, 2),
        'stride_length': round(stride_length, 4),
        'symmetry': round(symmetry, 4),
    }
