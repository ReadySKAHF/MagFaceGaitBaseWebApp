import time
import logging
import threading
from collections import deque
from typing import Optional, Tuple

import numpy as np

from . import gait_preprocess

logger = logging.getLogger(__name__)

_ID_WINDOW_SECONDS = 4.0
_ID_COMPUTE_INTERVAL = 1.0
_id_buffers: dict = {}
_id_lock = threading.Lock()


def _get_id_buffer(room_id):
    with _id_lock:
        if room_id not in _id_buffers:
            _id_buffers[room_id] = {'samples': deque(), 'last_compute': 0.0, 'last_result': None}
        return _id_buffers[room_id]


def push_keypoints(room_id, kp: np.ndarray):
    buf = _get_id_buffer(room_id)
    now = time.monotonic()
    buf['samples'].append((now, kp))
    cutoff = now - _ID_WINDOW_SECONDS
    while buf['samples'] and buf['samples'][0][0] < cutoff:
        buf['samples'].popleft()


def get_recent_keypoints(room_id) -> list:
    buf = _get_id_buffer(room_id)
    return list(buf['samples'])


def get_room_identity(room_id, threshold: float = 0.45) -> Optional[Tuple[Optional[object], float, float]]:
    from django.conf import settings
    if not getattr(settings, 'GAIT_IDENTIFICATION_ENABLED', False):
        return None

    buf = _get_id_buffer(room_id)
    if len(buf['samples']) < gait_preprocess.MIN_SEQUENCE_LEN:
        return None

    now = time.monotonic()
    if now - buf['last_compute'] < _ID_COMPUTE_INTERVAL:
        return buf['last_result']
    buf['last_compute'] = now

    frames = [kp for _, kp in buf['samples']]
    confidence = gait_preprocess.sequence_confidence(frames)
    emb = compute_gait_embedding(frames)
    if emb is None:
        buf['last_result'] = None
        return None

    person, score = identify(emb, threshold)
    buf['last_result'] = (person, score, confidence)
    return buf['last_result']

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
                from .gpgait_model import load_gpgait

                weights_path = getattr(settings, 'GPGAIT_MODEL_WEIGHTS_PATH', None)
                if weights_path and weights_path.exists():
                    _model_device = _resolve_device()
                    _model = load_gpgait(weights_path, device=_model_device)
                    logger.info('Загружены веса GPGait из %s (device=%s)', weights_path, _model_device)
                else:
                    logger.warning('Файл весов GPGait не найден – идентификация по походке отключена')
            except Exception as exc:
                logger.error('Не удалось загрузить GPGait: %s', exc)
                _model = None
            _model_loaded = True
            return _model

        if _model is not None:
            desired = _resolve_device()
            if desired != _model_device:
                logger.info('Переключение GPGait: %s -> %s', _model_device, desired)
                _model = _model.to(desired)
                _model_device = desired
        return _model


def compute_gait_embedding(frames: list) -> Optional[np.ndarray]:
    model = _get_model()
    if model is None:
        return None
    tensors = gait_preprocess.build_sequence_tensors(frames)
    if tensors is None:
        return None
    pose_x, bone_x, angle_x = (t.to(_model_device) for t in tensors)
    try:
        import torch
        with torch.inference_mode():
            parts = model(pose_x, bone_x, angle_x)
        emb = parts.mean(dim=0).squeeze(0).cpu().numpy()
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        return emb.astype(np.float32)
    except Exception as exc:
        logger.error('Ошибка при вычислении эмбеддинга походки: %s', exc)
        return None


def _rebuild_cache():
    global _embedding_matrix, _embedding_persons, _cache_built_at
    from .models import GaitTemplate
    embeddings, persons = [], []
    for template in GaitTemplate.objects.select_related('person').exclude(embedding=None):
        embeddings.append(np.asarray(template.embedding, dtype=np.float32))
        persons.append(template.person)
    _embedding_matrix = np.stack(embeddings).astype(np.float32) if embeddings else None
    _embedding_persons = persons
    _cache_built_at = time.monotonic()
    logger.info('Кэш эмбеддингов походки перестроен: %d шаблонов', len(embeddings))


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
