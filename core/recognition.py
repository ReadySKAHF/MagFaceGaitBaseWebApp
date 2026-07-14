import time
import logging
import threading
from typing import Optional, Tuple

import cv2
import numpy as np

from . import face_align

logger = logging.getLogger(__name__)

_embedding_cache: dict = {}
_embedding_matrix: Optional[np.ndarray] = None
_embedding_persons: list = []
_cache_built_at: float = 0.0
_CACHE_TTL = 30.0

_model = None
_model_loaded = False
_model_device = 'cpu'
_model_lock = threading.Lock()


def _resolve_device() -> str:
    from django.conf import settings
    import torch

    choice = getattr(settings, 'RECOGNITION_DEVICE', 'auto')
    cuda_ok = torch.cuda.is_available()
    if choice == 'cuda' and not cuda_ok:
        logger.warning('RECOGNITION_DEVICE=cuda, но CUDA недоступна – используется CPU')
        return 'cpu'
    if choice == 'cpu':
        return 'cpu'
    return 'cuda' if cuda_ok else 'cpu'


def _get_model():
    global _model, _model_loaded, _model_device
    with _model_lock:
        if not _model_loaded:
            try:
                from django.conf import settings
                from .magface import load_magface

                weights_path = getattr(settings, 'MODEL_WEIGHTS_PATH', None)
                if weights_path and weights_path.exists():
                    _model_device = _resolve_device()
                    _model = load_magface(weights_path, device=_model_device)
                    logger.info('Загружены веса MagFace из %s (device=%s)', weights_path, _model_device)
                else:
                    logger.warning('Файл весов MagFace не найден, используется fallback-эмбеддинг')
            except Exception as exc:
                logger.error('Не удалось загрузить MagFace: %s', exc)
                _model = None
            _model_loaded = True
            return _model

        if _model is not None:
            desired = _resolve_device()
            if desired != _model_device:
                logger.info('Переключение MagFace: %s -> %s', _model_device, desired)
                _model = _model.to(desired)
                _model_device = desired
        return _model


def detect_faces(img_bgr: np.ndarray) -> list:
    return face_align.detect_faces(img_bgr)


def get_embedding(img_bgr: np.ndarray) -> Optional[np.ndarray]:
    faces = detect_faces(img_bgr)
    if not faces:
        return None
    aligned = face_align.align_face(img_bgr, faces[0]['keypoints'])
    if aligned is None:
        return None
    return compute_face_embedding(aligned)


def compute_face_embedding(face_bgr: np.ndarray) -> Optional[np.ndarray]:
    model = _get_model()
    if model is None:
        return _fallback_embedding(face_bgr)
    try:
        import torch
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)
        tensor = ((tensor - 127.5) / 127.5).to(_model_device)
        with torch.inference_mode():
            emb = model(tensor).squeeze(0).cpu().numpy()
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        return emb.astype(np.float32)
    except Exception as exc:
        logger.error('Ошибка при вычислении эмбеддинга: %s', exc)
        return _fallback_embedding(face_bgr)


def _fallback_embedding(face: np.ndarray) -> np.ndarray:
    flat = face.flatten().astype(np.float32)
    norm = np.linalg.norm(flat)
    if norm > 0:
        flat = flat / norm
    return flat[:512] if len(flat) >= 512 else np.pad(flat, (0, 512 - len(flat)))


def _rebuild_cache():
    global _embedding_cache, _embedding_matrix, _embedding_persons, _cache_built_at
    from .models import PersonPhoto
    cache = {}
    embeddings, persons = [], []
    for photo in PersonPhoto.objects.select_related('person').exclude(embedding=None):
        emb = np.asarray(photo.embedding, dtype=np.float32)
        cache[photo.pk] = (emb, photo.person)
        embeddings.append(emb)
        persons.append(photo.person)
    _embedding_cache = cache
    _embedding_matrix = np.stack(embeddings).astype(np.float32) if embeddings else None
    _embedding_persons = persons
    _cache_built_at = time.monotonic()
    logger.info('Кэш эмбеддингов перестроен: %d фото', len(cache))


def invalidate_cache():
    global _cache_built_at
    _cache_built_at = 0.0


def identify(query_emb: np.ndarray, threshold: float = 0.45) -> Tuple[Optional[object], float]:
    if time.monotonic() - _cache_built_at > _CACHE_TTL:
        _rebuild_cache()

    if _embedding_matrix is None:
        return None, -1.0

    scores = _embedding_matrix @ query_emb
    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    best_person = _embedding_persons[best_idx]

    if best_score >= threshold:
        return best_person, best_score
    return None, best_score


def draw_overlay(frame: np.ndarray, results: list) -> np.ndarray:
    output = frame.copy()
    for res in results:
        x, y, w, h = res['bbox']
        color = res['color']
        label = res['label']
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
        pill_x, pill_y = x, y - 20 if y > 20 else y + h + 4
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.rectangle(output, (pill_x, pill_y - text_size[1] - 4), (pill_x + text_size[0] + 8, pill_y + 4), color, -1)
        cv2.putText(output, label, (pill_x + 4, pill_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return output
