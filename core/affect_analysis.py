import logging
import threading
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_landmarker = None
_landmarker_lock = threading.Lock()

_classifier = None
_classifier_lock = threading.Lock()
_CLASSIFIER_MODEL = 'trpakov/vit-face-expression'

_VALENCE = {
    'happy': 1.0, 'surprise': 0.3, 'neutral': 0.0,
    'sad': -1.0, 'angry': -1.0, 'fear': -1.0, 'disgust': -1.0,
}


def _resolve_device_index() -> int:
    from django.conf import settings
    import torch

    choice = getattr(settings, 'RECOGNITION_DEVICE', 'auto')
    cuda_ok = torch.cuda.is_available()
    if choice == 'cpu':
        return -1
    if choice == 'cuda' and not cuda_ok:
        return -1
    return 0 if cuda_ok else -1


def _get_landmarker():
    global _landmarker
    with _landmarker_lock:
        if _landmarker is None:
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions
            from django.conf import settings

            model_path = getattr(settings, 'FACE_LANDMARKER_MODEL_PATH', None)
            options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=False,
            )
            _landmarker = vision.FaceLandmarker.create_from_options(options)
        return _landmarker


def extract_blendshapes(face_bgr: np.ndarray) -> Optional[np.ndarray]:
    import mediapipe as mp

    landmarker = _get_landmarker()
    img_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = landmarker.detect(mp_image)
    if not result.face_blendshapes:
        return None
    return np.array([b.score for b in result.face_blendshapes[0]], dtype=np.float32)


def _get_classifier():
    global _classifier
    with _classifier_lock:
        if _classifier is None:
            from transformers import pipeline
            _classifier = pipeline('image-classification', model=_CLASSIFIER_MODEL, device=_resolve_device_index())
        return _classifier


def classify_affect(face_bgr: np.ndarray) -> Optional[dict]:
    try:
        from PIL import Image
        classifier = _get_classifier()
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        predictions = classifier(Image.fromarray(rgb))
        distribution = {p['label'].lower(): float(p['score']) for p in predictions}
        top = max(distribution, key=distribution.get)
        affect_score = sum(_VALENCE.get(label, 0.0) * score for label, score in distribution.items())
        return {'label': top, 'distribution': distribution, 'affect_score': round(affect_score, 4)}
    except Exception as exc:
        logger.error('Ошибка классификации аффекта: %s', exc)
        return None
