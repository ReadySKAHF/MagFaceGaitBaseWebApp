from typing import Dict, Optional, Tuple

import numpy as np

from . import gait_kinematics

ANOMALY_THRESHOLD = 3.0

STATE_NORMAL = 'норма'
STATE_ANOMALOUS = 'аномальное'


def zscore(value: float, mean: float, std: float) -> float:
    if std <= 1e-6:
        return 0.0
    return (value - mean) / std


def kinematic_score(features: dict, kin_mean: Dict[str, float], kin_std: Dict[str, float]) -> float:
    z_values = [
        zscore(features[name], kin_mean.get(name, features[name]), kin_std.get(name, 0.0))
        for name in gait_kinematics.FEATURE_NAMES
    ]
    return float(np.sqrt(np.mean(np.square(z_values))))


MIN_VARIANCE = 0.01


def mahalanobis_distance(point: np.ndarray, centroid: np.ndarray, covariance: np.ndarray) -> float:
    diff = point - centroid
    reg = covariance + np.eye(covariance.shape[0]) * MIN_VARIANCE
    try:
        inv_cov = np.linalg.inv(reg)
    except np.linalg.LinAlgError:
        inv_cov = np.linalg.pinv(reg)
    distance_sq = float(diff @ inv_cov @ diff.T)
    return float(np.sqrt(max(distance_sq, 0.0)))


def evaluate_state(point: np.ndarray, centroid: np.ndarray, covariance: np.ndarray) -> Tuple[float, str]:
    distance = mahalanobis_distance(point, centroid, covariance)
    category = STATE_ANOMALOUS if distance > ANOMALY_THRESHOLD else STATE_NORMAL
    return distance, category


def norm_to_arrays(individual_norm) -> Tuple[np.ndarray, np.ndarray]:
    centroid = np.array(individual_norm.centroid, dtype=np.float64)
    covariance = np.array(individual_norm.covariance, dtype=np.float64)
    return centroid, covariance
