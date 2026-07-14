import time
import logging
import threading

import cv2
import numpy as np

from . import recognition
from . import gait_recognition
from . import gait_risk
from . import gait_kinematics
from . import identity_fusion
from . import affect_analysis
from . import pfs_fusion
from . import decision as decision_module

logger = logging.getLogger(__name__)

_FACE_STALE_AFTER = 5.0
_face_state: dict = {}
_face_lock = threading.Lock()

_affect_state: dict = {}
_affect_lock = threading.Lock()

_PRESENCE_GAP = 15.0
_presence_state: dict = {}
_presence_lock = threading.Lock()


def _update_face_result(room_id, person, score, confidence):
    with _face_lock:
        _face_state[room_id] = {
            'person': person, 'score': score, 'confidence': confidence,
            'updated_at': time.monotonic(),
        }


def _get_face_result(room_id):
    with _face_lock:
        state = _face_state.get(room_id)
    if state is None or time.monotonic() - state['updated_at'] > _FACE_STALE_AFTER:
        return None
    return (state['person'], state['score'], state['confidence'])


def _maybe_update_affect(room_id, aligned_face):
    from django.conf import settings
    interval = getattr(settings, 'PFS_LIVE_INTERVAL_SECONDS', 3.0)
    with _affect_lock:
        state = _affect_state.get(room_id)
        if state is not None and time.monotonic() - state['computed_at'] < interval:
            return
    result = affect_analysis.classify_affect(aligned_face)
    if result is None:
        return
    with _affect_lock:
        _affect_state[room_id] = {'affect_score': result['affect_score'], 'computed_at': time.monotonic()}


def _get_affect_score(room_id):
    with _affect_lock:
        state = _affect_state.get(room_id)
    if state is None or time.monotonic() - state['computed_at'] > _FACE_STALE_AFTER:
        return None
    return state['affect_score']


def _compute_pfs(room_id, subject):
    from .models import HeartRateReading

    if subject is None:
        return None
    norm = getattr(subject, 'individual_norm', None)
    if norm is None:
        return None

    reading = HeartRateReading.objects.filter(person=subject).first()
    physio_score = abs(pfs_fusion.zscore(reading.bpm, norm.physio_mean, norm.physio_std)) if reading else 0.0

    affect_raw = _get_affect_score(room_id)
    affect_score = abs(pfs_fusion.zscore(affect_raw, norm.affect_mean, norm.affect_std)) if affect_raw is not None else 0.0

    kin_features = gait_kinematics.extract_kinematics(gait_recognition.get_recent_keypoints(room_id))
    kinematic_score_value = (
        pfs_fusion.kinematic_score(kin_features, norm.kinematic_mean, norm.kinematic_std)
        if kin_features is not None else 0.0
    )

    point = np.array([physio_score, affect_score, kinematic_score_value], dtype=np.float64)
    centroid, covariance = pfs_fusion.norm_to_arrays(norm)
    distance, state_category = pfs_fusion.evaluate_state(point, centroid, covariance)
    components = {
        'physio_score': round(physio_score, 4),
        'affect_score': round(affect_score, 4),
        'kinematic_score': round(kinematic_score_value, 4),
    }
    return distance, state_category, components


def _should_log(room_id, person_id, is_dangerous, decision) -> bool:
    key = (person_id if person_id is not None else -1, is_dangerous, decision)
    now = time.monotonic()
    with _presence_lock:
        state = _presence_state.get(room_id)
        same_and_continuous = (
            state is not None and state['key'] == key and now - state['last_seen'] <= _PRESENCE_GAP
        )
        _presence_state[room_id] = {'key': key, 'last_seen': now}
    return not same_and_continuous


def _keypoints_bbox(kp: np.ndarray, pad: int = 20):
    visible = kp[kp[:, 2] > 0.3]
    if len(visible) == 0:
        return None
    x_min, y_min = visible[:, 0].min(), visible[:, 1].min()
    x_max, y_max = visible[:, 0].max(), visible[:, 1].max()
    return (
        int(max(0, x_min - pad)), int(max(0, y_min - pad)),
        int(x_max - x_min + 2 * pad), int(y_max - y_min + 2 * pad),
    )


def process_room_frame(camera, room, frame: np.ndarray) -> list:
    from django.conf import settings
    from .models import RecognitionLog
    import django.core.files.base as django_files

    threshold = getattr(settings, 'RECOGNITION_THRESHOLD', 0.45)
    danger_threshold = getattr(settings, 'DANGER_THRESHOLD', 0.6)

    results = []

    if camera.mode == camera.MODE_FACE:
        faces = recognition.detect_faces(frame)
        best = None
        best_aligned = None
        for face in faces:
            aligned = recognition.face_align.align_face(frame, face['keypoints'])
            emb = recognition.compute_face_embedding(aligned) if aligned is not None else None
            confidence = recognition.face_align.face_confidence(frame, face) if aligned is not None else 0.0
            person, score = recognition.identify(emb, threshold) if emb is not None else (None, 0.0)
            color = (44, 78, 176) if person else (58, 64, 179)
            label = person.full_name if person else 'Неизвестный'
            results.append({'bbox': face['bbox'], 'label': label, 'color': color})
            if best is None or confidence > best[2]:
                best = (person, score, confidence)
                best_aligned = aligned
        if best is not None:
            _update_face_result(room.pk, *best)
            if best_aligned is not None:
                _maybe_update_affect(room.pk, best_aligned)
    else:
        kp = gait_risk.push_frame(room.pk, frame)
        if kp is not None:
            gait_recognition.push_keypoints(room.pk, kp)
            bbox = _keypoints_bbox(kp)
            if bbox is not None:
                ready = gait_risk.buffer_ready(room.pk)
                is_dangerous_now, _ = gait_risk.get_room_risk(room.pk, danger_threshold)
                if not ready:
                    label, color = 'Определение...', (106, 116, 121)
                elif is_dangerous_now:
                    label, color = 'Опасно!', (58, 64, 179)
                else:
                    label, color = 'Норма', (74, 138, 91)
                results.append({'bbox': bbox, 'label': label, 'color': color})

    face_result = _get_face_result(room.pk)
    gait_result = gait_recognition.get_room_identity(room.pk, threshold)
    subject, score_id, contribution = identity_fusion.fuse(face_result, gait_result)
    is_dangerous, risk_score = gait_risk.get_room_risk(room.pk, danger_threshold)

    logger.debug(
        'Комната %s: subject=%s score_id=%.3f contrib=%s risk=%.3f dangerous=%s',
        room.pk, subject.full_name if subject else 'неизвестен', score_id, contribution,
        risk_score, is_dangerous,
    )

    pfs_result = _compute_pfs(room.pk, subject)
    if pfs_result is not None:
        mahalanobis_distance, state_category, pfs_components = pfs_result
    else:
        mahalanobis_distance, state_category, pfs_components = None, '', {}
    built_decision = decision_module.build_decision(subject, score_id, contribution, state_category, pfs_components)

    person_id = subject.pk if subject else None
    if _should_log(room.pk, person_id, is_dangerous, built_decision['decision']):
        try:
            _, buf = cv2.imencode('.jpg', frame)
            django_file = django_files.ContentFile(buf.tobytes(), name='snap.jpg')
            RecognitionLog.objects.create(
                room=room,
                camera=camera,
                person=subject,
                snapshot=django_file,
                similarity_score=round(face_result[1], 4) if face_result else 0.0,
                score_id=score_id,
                channel_contribution=contribution,
                risk_score=round(risk_score, 4),
                is_dangerous=is_dangerous,
                mahalanobis_distance=mahalanobis_distance,
                state_category=state_category,
                pfs_components=pfs_components,
                decision=built_decision['decision'],
            )
        except Exception as exc:
            logger.error('Не удалось сохранить лог: %s', exc)

    return results
