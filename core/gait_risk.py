import math
import time
import logging
import threading
from collections import deque
from typing import Optional, Tuple

import numpy as np

from . import pose_estimation

logger = logging.getLogger(__name__)

_MAX_MISSED_FRAMES = 15
_COMPUTE_INTERVAL = 0.3
_POSE_SAMPLE_INTERVAL = 0.1

L_SHOULDER, R_SHOULDER = 5, 6
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
MIN_VISIBILITY = 0.3

_REF_SPEED = 2.0
_REF_JERK = 3.0
_REF_STABILITY = 0.15
_REF_ARM_RAISE = 0.6
_REF_LEAN_DEG = 40.0

_WEIGHTS = {'speed': 0.30, 'jerk': 0.20, 'stability': 0.20, 'arms': 0.15, 'lean': 0.15}

_buffers: dict = {}
_lock = threading.Lock()


def _get_buffer(room_id):
    with _lock:
        if room_id not in _buffers:
            from django.conf import settings
            window = getattr(settings, 'GAIT_RISK_WINDOW', 15)
            _buffers[room_id] = {
                'samples': deque(maxlen=window),
                'missed': 0,
                'last_compute': 0.0,
                'last_result': (False, 0.0),
                'last_pose_at': 0.0,
                'last_kp': None,
            }
        return _buffers[room_id]


def push_frame(room_id, frame) -> Optional[np.ndarray]:
    buf = _get_buffer(room_id)

    now = time.monotonic()
    if now - buf['last_pose_at'] < _POSE_SAMPLE_INTERVAL:
        return buf['last_kp']
    buf['last_pose_at'] = now

    kp = pose_estimation.extract_keypoints(frame)
    buf['last_kp'] = kp

    if kp is None:
        buf['missed'] += 1
        if buf['missed'] > _MAX_MISSED_FRAMES:
            buf['samples'].clear()
        return None
    buf['missed'] = 0
    buf['samples'].append((now, kp))
    return kp


def _center(kp: np.ndarray, i: int, j: int) -> np.ndarray:
    return (kp[i, :2] + kp[j, :2]) / 2.0


def _body_scale(kp: np.ndarray) -> float:
    scale = float(np.linalg.norm(_center(kp, L_SHOULDER, R_SHOULDER) - _center(kp, L_HIP, R_HIP)))
    return scale if scale > 1e-3 else 1.0


def _compute_features(samples) -> Optional[dict]:
    hips, scales, times = [], [], []
    for t, kp in samples:
        if kp[L_HIP, 2] < MIN_VISIBILITY or kp[R_HIP, 2] < MIN_VISIBILITY:
            continue
        hips.append(_center(kp, L_HIP, R_HIP))
        scales.append(_body_scale(kp))
        times.append(t)
    if len(hips) < 3:
        return None

    hips = np.array(hips)
    scale = float(np.mean(scales))

    speeds = [
        float(np.linalg.norm(hips[i] - hips[i - 1]) / scale / max(times[i] - times[i - 1], 1e-3))
        for i in range(1, len(hips))
    ]
    speed = float(np.mean(speeds[-3:]))

    jerk = 0.0
    if len(speeds) >= 2:
        jerks = [
            abs(speeds[i] - speeds[i - 1]) / max(times[i + 1] - times[i], 1e-3)
            for i in range(1, len(speeds))
        ]
        jerk = float(np.mean(jerks[-3:])) if jerks else 0.0

    stability = float(np.std(hips, axis=0).mean() / scale)

    _, last_kp = samples[-1]
    last_scale = _body_scale(last_kp)
    arm_raise = 0.0
    if last_kp[L_WRIST, 2] >= MIN_VISIBILITY:
        arm_raise = max(arm_raise, (last_kp[L_SHOULDER, 1] - last_kp[L_WRIST, 1]) / last_scale)
    if last_kp[R_WRIST, 2] >= MIN_VISIBILITY:
        arm_raise = max(arm_raise, (last_kp[R_SHOULDER, 1] - last_kp[R_WRIST, 1]) / last_scale)
    arm_raise = max(0.0, arm_raise)

    shoulder = _center(last_kp, L_SHOULDER, R_SHOULDER)
    hip = _center(last_kp, L_HIP, R_HIP)
    dx, dy = shoulder[0] - hip[0], shoulder[1] - hip[1]
    lean_deg = abs(math.degrees(math.atan2(dx, -dy))) if (dx or dy) else 0.0

    return {'speed': speed, 'jerk': jerk, 'stability': stability, 'arms': arm_raise, 'lean': lean_deg}


def _score_features(features: dict) -> float:
    sub_scores = {
        'speed': min(1.0, features['speed'] / _REF_SPEED),
        'jerk': min(1.0, features['jerk'] / _REF_JERK),
        'stability': min(1.0, features['stability'] / _REF_STABILITY),
        'arms': min(1.0, features['arms'] / _REF_ARM_RAISE),
        'lean': min(1.0, features['lean'] / _REF_LEAN_DEG),
    }
    return sum(_WEIGHTS[k] * v for k, v in sub_scores.items())


def _min_samples() -> int:
    from django.conf import settings
    return getattr(settings, 'GAIT_RISK_MIN_SAMPLES', 5)


def buffer_ready(room_id) -> bool:
    return len(_get_buffer(room_id)['samples']) >= _min_samples()


def get_room_risk(room_id, threshold: float = 0.6) -> Tuple[bool, float]:
    buf = _get_buffer(room_id)
    if len(buf['samples']) < _min_samples():
        return False, 0.0

    now = time.monotonic()
    if now - buf['last_compute'] < _COMPUTE_INTERVAL:
        return buf['last_result']

    buf['last_compute'] = now
    features = _compute_features(list(buf['samples']))
    if features is None:
        buf['last_result'] = (False, 0.0)
        return buf['last_result']

    risk_score = _score_features(features)
    buf['last_result'] = (risk_score >= threshold, risk_score)
    return buf['last_result']
