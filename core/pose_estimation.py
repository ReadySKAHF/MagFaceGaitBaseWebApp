import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_landmarker = None

_MAX_DETECT_SIDE = 640

_COCO_FROM_BLAZEPOSE = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

MIN_VISIBILITY = 0.3
_CORE_JOINTS = [5, 6, 11, 12]


def _get_landmarker():
    global _landmarker
    if _landmarker is None:
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from django.conf import settings

        model_path = getattr(settings, 'MEDIAPIPE_POSE_MODEL_PATH', None)
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
        )
        _landmarker = vision.PoseLandmarker.create_from_options(options)
    return _landmarker


def extract_keypoints(frame_bgr: np.ndarray) -> Optional[np.ndarray]:
    import mediapipe as mp

    landmarker = _get_landmarker()
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, _MAX_DETECT_SIDE / max(h, w))
    small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame_bgr

    img_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = landmarker.detect(mp_image)
    if not result.pose_landmarks:
        return None

    landmarks = result.pose_landmarks[0]
    coco = np.zeros((17, 3), dtype=np.float32)
    for coco_idx, bp_idx in enumerate(_COCO_FROM_BLAZEPOSE):
        lm = landmarks[bp_idx]
        coco[coco_idx] = (lm.x * w, lm.y * h, lm.visibility)

    if np.any(coco[_CORE_JOINTS, 2] < MIN_VISIBILITY):
        return None
    return coco
