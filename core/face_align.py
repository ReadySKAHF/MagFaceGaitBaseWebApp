import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_detector = None

_MAX_DETECT_SIDE = 640

_REF_POINTS = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.1396, 92.2848],
], dtype=np.float32)


def _get_detector():
    global _detector
    if _detector is None:
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from django.conf import settings

        model_path = getattr(settings, 'MEDIAPIPE_FACE_MODEL_PATH', None)
        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            min_detection_confidence=0.5,
        )
        _detector = vision.FaceDetector.create_from_options(options)
    return _detector


def detect_faces(img_bgr: np.ndarray) -> list:
    import mediapipe as mp

    detector = _get_detector()
    h, w = img_bgr.shape[:2]
    scale = min(1.0, _MAX_DETECT_SIDE / max(h, w))
    small = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr
    sh, sw = small.shape[:2]

    img_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = detector.detect(mp_image)
    if not result.detections:
        return []

    faces = []
    for det in result.detections:
        bb = det.bounding_box
        bbox = (
            max(0, int(bb.origin_x / scale)), max(0, int(bb.origin_y / scale)),
            int(bb.width / scale), int(bb.height / scale),
        )
        kps = np.array(
            [[kp.x * sw / scale, kp.y * sh / scale] for kp in det.keypoints],
            dtype=np.float32,
        )
        faces.append({'bbox': bbox, 'keypoints': kps})
    return faces


_REF_BLUR_VARIANCE = 150.0
_REF_FACE_SIZE_RATIO = 0.15


def blur_score(face_bgr: np.ndarray) -> float:
    if face_bgr is None or face_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return float(min(1.0, variance / _REF_BLUR_VARIANCE))


def face_confidence(frame_bgr: np.ndarray, face: dict) -> float:
    x, y, w, h = face['bbox']
    crop = frame_bgr[max(0, y):y + h, max(0, x):x + w]
    blur = blur_score(crop)
    size_ratio = min(1.0, (h / frame_bgr.shape[0]) / _REF_FACE_SIZE_RATIO)
    return round(0.6 * blur + 0.4 * size_ratio, 4)


def align_face(img_bgr: np.ndarray, keypoints: np.ndarray, size: int = 112):
    if keypoints.shape[0] < 4:
        return None

    eyes = keypoints[:2]
    eyes = eyes[np.argsort(eyes[:, 0])]
    mouth_center = keypoints[3]
    src_points = np.stack([eyes[0], eyes[1], mouth_center]).astype(np.float32)

    M, _ = cv2.estimateAffinePartial2D(src_points, _REF_POINTS, method=cv2.LMEDS)
    if M is None:
        return None
    return cv2.warpAffine(img_bgr, M, (size, size), borderValue=(0, 0, 0))
