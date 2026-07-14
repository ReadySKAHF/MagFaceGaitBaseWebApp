import json
import time
import logging

import cv2
from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.http import (
    JsonResponse, StreamingHttpResponse, HttpResponseRedirect,
)
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.utils.dateparse import parse_datetime
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

from . import affect_analysis, audit, decision, gait_kinematics, gait_preprocess, gait_recognition, pfs_fusion, pose_estimation, recognition
from .authz import admin_required, is_admin
from .forms import AppSettingsForm, CameraForm, DeviceForm, LogFilterForm, PersonForm, PersonPhotoForm, RoomForm
from .models import (
    MIN_GAIT_PASSES, MIN_PHOTOS_RECOMMENDED, ApiToken, AuditLogEntry, Camera, Device, GaitTemplate,
    HeartRateReading, IndividualNorm, Person, PersonPhoto, RecognitionLog, Room,
)
from .recognition import draw_overlay, get_embedding, invalidate_cache
from .camera_thread import get_capture, get_recognition_worker

logger = logging.getLogger(__name__)


def _sidebar_stats():
    return {
        'total_persons': Person.objects.count(),
        'total_photos': PersonPhoto.objects.count(),
        'active_cameras': Camera.objects.filter(is_active=True).count(),
        'total_rooms': Room.objects.count(),
    }


def _pulse_info(person, cache):
    if person is None:
        return None
    if person.pk not in cache:
        cache[person.pk] = HeartRateReading.objects.filter(person=person).first()
    reading = cache[person.pk]
    if reading is None:
        return None
    stale_after = getattr(settings, 'HEART_RATE_STALE_AFTER_MINUTES', 30)
    age_minutes = (timezone.now() - reading.recorded_at).total_seconds() / 60
    return {
        'bpm': reading.bpm,
        'time': timezone.localtime(reading.recorded_at).strftime('%H:%M'),
        'stale': age_minutes > stale_after,
    }


@admin_required
def persons_list(request):
    persons = Person.objects.prefetch_related('photos').all()
    return render(request, 'core/persons_list.html', {
        'persons': persons,
        **_sidebar_stats(),
    })


@admin_required
def person_add(request):
    form = PersonForm(request.POST or None)
    if form.is_valid():
        person = form.save()
        audit.log_event(
            AuditLogEntry.EVENT_PERSON_CREATED, 'web', actor=request.user.get_username(), request=request,
            description=f'Person#{person.pk} ({person.full_name})',
        )
        messages.success(request, f'Человек «{person.full_name}» добавлен.')
        return redirect('person_edit', pk=person.pk)
    return render(request, 'core/person_form.html', {
        'form': form,
        'title': 'Добавить человека',
        **_sidebar_stats(),
    })


@admin_required
def person_edit(request, pk):
    person = get_object_or_404(Person, pk=pk)
    form = PersonForm(request.POST or None, instance=person)
    if form.is_valid():
        form.save()
        messages.success(request, 'Данные сохранены.')
        return redirect('person_edit', pk=person.pk)

    norm_rooms = []
    for room in Room.objects.filter(cameras__is_active=True).distinct():
        face_camera = room.cameras.filter(mode=Camera.MODE_FACE, is_active=True).first()
        gait_camera = room.cameras.filter(mode=Camera.MODE_GAIT, is_active=True).first()
        norm_rooms.append({
            'pk': room.pk,
            'name': room.name,
            'face_camera_id': face_camera.pk if face_camera else None,
            'gait_camera_id': gait_camera.pk if gait_camera else None,
        })

    return render(request, 'core/person_form.html', {
        'form': form,
        'person': person,
        'photos': person.photos.all(),
        'gait_templates': person.gait_templates.all(),
        'gait_cameras': Camera.objects.filter(mode=Camera.MODE_GAIT, is_active=True),
        'MIN_GAIT_PASSES': MIN_GAIT_PASSES,
        'MIN_PHOTOS_RECOMMENDED': MIN_PHOTOS_RECOMMENDED,
        'GAIT_CAPTURE_SECONDS': int(getattr(settings, 'GAIT_CAPTURE_SECONDS', 4)),
        'individual_norm': getattr(person, 'individual_norm', None),
        'norm_rooms': norm_rooms,
        'NORM_CAPTURE_TICKS': int(getattr(settings, 'NORM_CAPTURE_TICKS', 6)),
        'NORM_CAPTURE_TICK_SECONDS': int(getattr(settings, 'NORM_CAPTURE_TICK_SECONDS', 4)),
        'NORM_CAPTURE_TOTAL_SECONDS': int(
            getattr(settings, 'NORM_CAPTURE_TICKS', 6) * getattr(settings, 'NORM_CAPTURE_TICK_SECONDS', 4)
        ),
        'title': f'Редактировать: {person.full_name}',
        **_sidebar_stats(),
    })


def _save_person_photo(person, uploaded):
    import numpy as np
    from PIL import Image
    img = Image.open(uploaded).convert('RGB')
    img_np = np.array(img)
    img_bgr = img_np[:, :, ::-1].copy()
    emb = get_embedding(img_bgr)
    uploaded.seek(0)
    photo = PersonPhoto(person=person)
    photo.image.save(uploaded.name, uploaded, save=False)
    if emb is not None:
        photo.embedding = emb
    photo.save()
    invalidate_cache()
    return photo, emb is not None


@admin_required
def photo_upload(request, pk):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    person = get_object_or_404(Person, pk=pk)
    uploaded_files = request.FILES.getlist('photos')
    if not uploaded_files:
        return JsonResponse({'error': 'Файлы не выбраны'}, status=400)

    photos = []
    errors = []
    for uploaded in uploaded_files:
        try:
            photo, has_embedding = _save_person_photo(person, uploaded)
            photos.append({
                'id': photo.pk,
                'url': photo.image.url,
                'has_embedding': has_embedding,
            })
        except Exception as exc:
            logger.error('Ошибка при обработке фото %s: %s', uploaded.name, exc)
            errors.append(f'{uploaded.name}: {exc}')

    return JsonResponse({'photos': photos, 'errors': errors})


@admin_required
@require_POST
def person_delete(request, pk):
    person = get_object_or_404(Person, pk=pk)
    name = person.full_name
    reason = request.POST.get('reason', '').strip() or 'Причина не указана'
    audit.log_event(
        AuditLogEntry.EVENT_PERSON_DELETED, 'web', actor=request.user.get_username(), request=request,
        description=f'Person#{pk} ({name}); основание: {reason}',
    )
    person.delete()
    invalidate_cache()
    gait_recognition.invalidate_cache()
    messages.success(request, f'Человек «{name}» удалён.')
    return redirect('persons_list')


@admin_required
@require_POST
def photo_delete(request, pk):
    photo = get_object_or_404(PersonPhoto, pk=pk)
    person_pk = photo.person_id
    photo.delete()
    invalidate_cache()
    return redirect('person_edit', pk=person_pk)


@admin_required
def webcam_capture(request, pk):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    person = get_object_or_404(Person, pk=pk)
    try:
        import base64
        import numpy as np
        from django.core.files.base import ContentFile

        data = json.loads(request.body)
        img_data = data.get('image', '')
        if ',' in img_data:
            img_data = img_data.split(',', 1)[1]
        raw = base64.b64decode(img_data)
        np_arr = np.frombuffer(raw, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return JsonResponse({'error': 'Не удалось декодировать изображение'}, status=400)
        emb = get_embedding(img_bgr)
        _, buf = cv2.imencode('.jpg', img_bgr)
        photo = PersonPhoto(person=person)
        photo.image.save(f'webcam_{person.pk}_{int(time.time())}.jpg', ContentFile(buf.tobytes()), save=False)
        if emb is not None:
            photo.embedding = emb
        photo.save()
        invalidate_cache()
        return JsonResponse({
            'id': photo.pk,
            'url': photo.image.url,
            'has_embedding': emb is not None,
        })
    except Exception as exc:
        logger.error('Ошибка webcam_capture: %s', exc)
        return JsonResponse({'error': str(exc)}, status=500)


@admin_required
@require_POST
def gait_capture(request, pk):
    person = get_object_or_404(Person, pk=pk)
    try:
        camera_id = json.loads(request.body).get('camera_id')
    except (ValueError, TypeError):
        camera_id = None
    camera = get_object_or_404(Camera, pk=camera_id, mode=Camera.MODE_GAIT) if camera_id else None
    if camera is None:
        return JsonResponse({'error': 'Не указана камера походки'}, status=400)

    capture = get_capture(camera.pk, camera.source)
    capture.add_client()
    try:
        duration = getattr(settings, 'GAIT_CAPTURE_SECONDS', 4.0)
        frames = []
        deadline = time.time() + duration
        while time.time() < deadline:
            frame = capture.get_frame()
            if frame is not None:
                frames.append(pose_estimation.extract_keypoints(frame))
            time.sleep(0.1)
    finally:
        capture.remove_client()

    confidence = gait_preprocess.sequence_confidence(frames)
    emb = gait_recognition.compute_gait_embedding(frames)
    if emb is None:
        return JsonResponse({'error': 'Не удалось выделить устойчивую последовательность позы. Пройдите ещё раз перед камерой.'}, status=400)

    template = GaitTemplate.objects.create(person=person, embedding=emb, confidence=confidence)
    gait_recognition.invalidate_cache()
    return JsonResponse({
        'id': template.pk,
        'confidence': round(confidence, 2),
        'pass_count': person.gait_pass_count(),
        'complete': person.has_gait_template(),
    })


@admin_required
@require_POST
def gait_template_delete(request, pk):
    template = get_object_or_404(GaitTemplate, pk=pk)
    person_pk = template.person_id
    template.delete()
    gait_recognition.invalidate_cache()
    return redirect('person_edit', pk=person_pk)


@admin_required
@require_POST
def norm_capture(request, pk):
    import numpy as np

    person = get_object_or_404(Person, pk=pk)
    try:
        room_id = json.loads(request.body).get('room_id')
    except (ValueError, TypeError):
        room_id = None
    room = get_object_or_404(Room, pk=room_id) if room_id else None
    if room is None:
        return JsonResponse({'error': 'Не указана комната'}, status=400)

    face_camera = room.cameras.filter(mode=Camera.MODE_FACE, is_active=True).first()
    gait_camera = room.cameras.filter(mode=Camera.MODE_GAIT, is_active=True).first()
    if face_camera is None and gait_camera is None:
        return JsonResponse({'error': 'В комнате нет активных камер'}, status=400)

    face_cap = get_capture(face_camera.pk, face_camera.source) if face_camera else None
    gait_cap = get_capture(gait_camera.pk, gait_camera.source) if gait_camera else None
    if face_cap:
        face_cap.add_client()
    if gait_cap:
        gait_cap.add_client()

    tick_seconds = getattr(settings, 'NORM_CAPTURE_TICK_SECONDS', 4.0)
    tick_count = getattr(settings, 'NORM_CAPTURE_TICKS', 6)
    affect_samples, kinematic_samples = [], []
    try:
        for _ in range(tick_count):
            deadline = time.time() + tick_seconds
            pose_buffer = []
            best_affect, best_confidence = None, -1.0
            while time.time() < deadline:
                if face_cap is not None:
                    frame = face_cap.get_frame()
                    if frame is not None:
                        faces = recognition.detect_faces(frame)
                        if faces:
                            aligned = recognition.face_align.align_face(frame, faces[0]['keypoints'])
                            confidence = recognition.face_align.face_confidence(frame, faces[0])
                            if aligned is not None and confidence > best_confidence:
                                affect_result = affect_analysis.classify_affect(aligned)
                                if affect_result is not None:
                                    best_affect, best_confidence = affect_result['affect_score'], confidence
                if gait_cap is not None:
                    frame = gait_cap.get_frame()
                    if frame is not None:
                        kp = pose_estimation.extract_keypoints(frame)
                        if kp is not None:
                            pose_buffer.append((time.time(), kp))
                time.sleep(0.1)
            if best_affect is not None:
                affect_samples.append(best_affect)
            if pose_buffer:
                features = gait_kinematics.extract_kinematics(pose_buffer)
                if features is not None:
                    kinematic_samples.append(features)
    finally:
        if face_cap:
            face_cap.remove_client()
        if gait_cap:
            gait_cap.remove_client()

    if not affect_samples and not kinematic_samples:
        return JsonResponse({'error': 'Не удалось собрать данные – человек не был виден камерам во время записи.'}, status=400)

    readings = list(HeartRateReading.objects.filter(person=person).values_list('bpm', flat=True)[:50])
    physio_mean = float(np.mean(readings)) if readings else 70.0
    physio_std = float(np.std(readings)) if len(readings) > 1 else 5.0

    affect_mean = float(np.mean(affect_samples)) if affect_samples else 0.0
    affect_std = float(np.std(affect_samples)) if len(affect_samples) > 1 else 0.2

    kin_mean, kin_std = {}, {}
    for name in gait_kinematics.FEATURE_NAMES:
        values = [s[name] for s in kinematic_samples]
        kin_mean[name] = float(np.mean(values)) if values else 0.0
        kin_std[name] = float(np.std(values)) if len(values) > 1 else 0.1

    sample_count = max(len(affect_samples), len(kinematic_samples))
    points = []
    for i in range(sample_count):
        physio_score = 0.0
        affect_score = abs(pfs_fusion.zscore(affect_samples[i], affect_mean, affect_std)) if i < len(affect_samples) else 0.0
        kinematic_score_value = (
            pfs_fusion.kinematic_score(kinematic_samples[i], kin_mean, kin_std)
            if i < len(kinematic_samples) else 0.0
        )
        points.append([physio_score, affect_score, kinematic_score_value])

    points_arr = np.array(points, dtype=np.float64)
    centroid = points_arr.mean(axis=0)
    if len(points) > 1:
        covariance = np.atleast_2d(np.cov(points_arr, rowvar=False))
    else:
        covariance = np.eye(3) * 0.1
    if covariance.shape != (3, 3):
        covariance = np.eye(3) * 0.1

    IndividualNorm.objects.update_or_create(
        person=person,
        defaults={
            'physio_mean': physio_mean, 'physio_std': physio_std,
            'affect_mean': affect_mean, 'affect_std': affect_std,
            'kinematic_mean': kin_mean, 'kinematic_std': kin_std,
            'centroid': centroid.tolist(), 'covariance': covariance.tolist(),
            'sample_count': sample_count,
        },
    )
    return JsonResponse({
        'ok': True, 'sample_count': sample_count,
        'affect_samples': len(affect_samples), 'kinematic_samples': len(kinematic_samples),
    })


@login_required
def rooms_list(request):
    rooms = Room.objects.prefetch_related('cameras').all()
    return render(request, 'core/rooms_list.html', {
        'rooms': rooms,
        **_sidebar_stats(),
    })


@admin_required
def room_add(request):
    form = RoomForm(request.POST or None)
    if form.is_valid():
        room = form.save()
        messages.success(request, f'Комната «{room.name}» добавлена.')
        return redirect('rooms_list')
    return render(request, 'core/room_form.html', {
        'form': form,
        'title': 'Добавить комнату',
        **_sidebar_stats(),
    })


@admin_required
def room_edit(request, pk):
    room = get_object_or_404(Room, pk=pk)
    form = RoomForm(request.POST or None, instance=room)
    if form.is_valid():
        form.save()
        messages.success(request, 'Комната обновлена.')
        return redirect('rooms_list')
    return render(request, 'core/room_form.html', {
        'form': form,
        'room': room,
        'title': f'Редактировать: {room.name}',
        **_sidebar_stats(),
    })


@admin_required
@require_POST
def room_delete(request, pk):
    room = get_object_or_404(Room, pk=pk)
    name = room.name
    room.delete()
    messages.success(request, f'Комната «{name}» удалена.')
    return redirect('rooms_list')


@login_required
def room_detail(request, pk):
    room = get_object_or_404(Room, pk=pk)
    cameras = room.cameras.filter(is_active=True)
    return render(request, 'core/room_detail.html', {
        'room': room,
        'cameras': cameras,
        **_sidebar_stats(),
    })


def _log_to_ajax_dict(log, viewer_is_admin, pulse_cache):
    person = log.person
    if viewer_is_admin:
        identity = {
            'person': person.full_name if person else None,
            'faculty': person.faculty if person else '',
            'group': person.group_number if person else '',
            'snapshot': log.snapshot.url if log.snapshot else '',
        }
    else:
        identity = {
            'person': str(person.subject_uid) if person else None,
            'faculty': '', 'group': '', 'snapshot': '',
        }
    return {
        'id': log.pk,
        'timestamp': log.timestamp.strftime('%H:%M:%S'),
        **identity,
        'score': f'{log.similarity_score:.2f}',
        'score_id': f'{log.score_id:.2f}',
        'channel_contribution': log.channel_contribution,
        'state_category': log.state_category,
        'decision': log.decision,
        'pfs_components': log.pfs_components,
        'risk_score': f'{log.risk_score:.2f}',
        'is_dangerous': log.is_dangerous,
        'known': log.is_known,
        'pulse': _pulse_info(person, pulse_cache) if viewer_is_admin else None,
    }


@login_required
def room_log_ajax(request, room_id):
    logs = RecognitionLog.objects.filter(room_id=room_id).select_related('person')[:20]
    pulse_cache = {}
    viewer_is_admin = is_admin(request.user)
    data = [_log_to_ajax_dict(log, viewer_is_admin, pulse_cache) for log in logs]
    return JsonResponse({'logs': data})


@admin_required
def cameras_list(request):
    cameras = Camera.objects.all()
    return render(request, 'core/cameras_list.html', {
        'cameras': cameras,
        **_sidebar_stats(),
    })


@admin_required
def camera_add(request):
    form = CameraForm(request.POST or None)
    if form.is_valid():
        camera = form.save()
        messages.success(request, f'Камера «{camera.name}» добавлена.')
        return redirect('cameras_list')
    return render(request, 'core/camera_form.html', {
        'form': form,
        'title': 'Добавить камеру',
        **_sidebar_stats(),
    })


@admin_required
def camera_edit(request, pk):
    camera = get_object_or_404(Camera, pk=pk)
    form = CameraForm(request.POST or None, instance=camera)
    if form.is_valid():
        form.save()
        messages.success(request, 'Камера обновлена.')
        return redirect('cameras_list')
    return render(request, 'core/camera_form.html', {
        'form': form,
        'camera': camera,
        'title': f'Редактировать: {camera.name}',
        **_sidebar_stats(),
    })


@admin_required
@require_POST
def camera_delete(request, pk):
    camera = get_object_or_404(Camera, pk=pk)
    name = camera.name
    camera.delete()
    messages.success(request, f'Камера «{name}» удалена.')
    return redirect('cameras_list')


@admin_required
def camera_test(request, pk):
    camera = get_object_or_404(Camera, pk=pk)
    try:
        capture = get_capture(camera.pk, camera.source)
        capture.add_client()
        for _ in range(30):
            if capture.get_frame() is not None:
                break
            time.sleep(0.1)
        ok = capture.get_frame() is not None
        capture.remove_client()
        return JsonResponse({'ok': ok, 'message': 'Подключение успешно' if ok else 'Не удалось получить кадр'})
    except Exception as exc:
        return JsonResponse({'ok': False, 'message': str(exc)})


@login_required
def stream_page(request, camera_id):
    camera = get_object_or_404(Camera, pk=camera_id)
    return render(request, 'core/stream.html', {
        'camera': camera,
        **_sidebar_stats(),
    })


@login_required
def mjpeg_stream(request, camera_id):
    camera = get_object_or_404(Camera, pk=camera_id)
    recognize = request.GET.get('recognize', '1') == '1'

    def generate():
        capture = get_capture(camera.pk, camera.source)
        capture.add_client()
        worker = None
        if recognize:
            worker = get_recognition_worker(camera)
            worker.add_client()
        logger.info('Стрим камеры %s запущен (recognize=%s)', camera.name, recognize)
        try:
            for _ in range(100):
                if capture.get_frame() is not None:
                    break
                time.sleep(0.1)

            while True:
                frame = capture.get_frame()
                if frame is None:
                    time.sleep(0.05)
                    continue

                if worker is not None:
                    try:
                        frame = draw_overlay(frame, worker.get_results())
                    except Exception as exc:
                        logger.error('draw_overlay error: %s', exc)

                ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if not ok:
                    continue
                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' +
                    buf.tobytes() +
                    b'\r\n'
                )
                time.sleep(0.033)
        except Exception as exc:
            logger.error('Stream generator error: %s', exc)
        finally:
            capture.remove_client()
            if worker is not None:
                worker.remove_client()
            logger.info('Стрим камеры %s клиент отключился', camera.name)

    return StreamingHttpResponse(
        generate(),
        content_type='multipart/x-mixed-replace; boundary=frame',
    )


@login_required
def stream_log_ajax(request, camera_id):
    logs = RecognitionLog.objects.filter(camera_id=camera_id).select_related('person')[:20]
    pulse_cache = {}
    viewer_is_admin = is_admin(request.user)
    data = [_log_to_ajax_dict(log, viewer_is_admin, pulse_cache) for log in logs]
    return JsonResponse({'logs': data})


@login_required
def log_list(request):
    form = LogFilterForm(request.GET or None)
    qs = RecognitionLog.objects.select_related('person', 'camera').all()

    if form.is_valid():
        if form.cleaned_data.get('camera'):
            qs = qs.filter(camera=form.cleaned_data['camera'])
        if form.cleaned_data.get('person'):
            qs = qs.filter(person=form.cleaned_data['person'])
        if form.cleaned_data.get('date_from'):
            qs = qs.filter(timestamp__date__gte=form.cleaned_data['date_from'])
        if form.cleaned_data.get('date_to'):
            qs = qs.filter(timestamp__date__lte=form.cleaned_data['date_to'])
        known = form.cleaned_data.get('known')
        if known == 'yes':
            qs = qs.filter(person__isnull=False)
        elif known == 'no':
            qs = qs.filter(person__isnull=True)

    paginator = Paginator(qs, 30)
    page = paginator.get_page(request.GET.get('page'))
    return render(request, 'core/log.html', {
        'form': form,
        'page': page,
        **_sidebar_stats(),
    })


@admin_required
def audit_log_list(request):
    qs = AuditLogEntry.objects.all()
    paginator = Paginator(qs, 50)
    page = paginator.get_page(request.GET.get('page'))
    return render(request, 'core/audit_log.html', {
        'page': page,
        **_sidebar_stats(),
    })


@admin_required
def app_settings(request):
    import torch

    form = AppSettingsForm(request.POST or None, initial={
        'recognition_threshold': getattr(settings, 'RECOGNITION_THRESHOLD', 0.45),
        'danger_threshold': getattr(settings, 'DANGER_THRESHOLD', 0.6),
        'recognition_device': getattr(settings, 'RECOGNITION_DEVICE', 'auto'),
    })
    if form.is_valid():
        settings.RECOGNITION_THRESHOLD = form.cleaned_data['recognition_threshold']
        settings.DANGER_THRESHOLD = form.cleaned_data['danger_threshold']
        settings.RECOGNITION_DEVICE = form.cleaned_data['recognition_device']
        audit.log_event(
            AuditLogEntry.EVENT_CONFIG_CHANGED, 'web', actor=request.user.get_username(), request=request,
            description=f'threshold={settings.RECOGNITION_THRESHOLD}, danger={settings.DANGER_THRESHOLD}, device={settings.RECOGNITION_DEVICE}',
        )
        messages.success(request, 'Настройки сохранены.')
        return redirect('settings')

    cuda_available = torch.cuda.is_available()
    return render(request, 'core/settings.html', {
        'form': form,
        'cuda_available': cuda_available,
        'cuda_name': torch.cuda.get_device_name(0) if cuda_available else None,
        **_sidebar_stats(),
    })


@admin_required
def devices_list(request):
    devices = Device.objects.select_related('person').all()
    return render(request, 'core/devices_list.html', {
        'devices': devices,
        **_sidebar_stats(),
    })


@admin_required
def device_add(request):
    form = DeviceForm(request.POST or None)
    if form.is_valid():
        device = form.save()
        messages.success(request, f'Устройство «{device.name}» добавлено.')
        return redirect('device_edit', device.pk)
    return render(request, 'core/device_form.html', {
        'form': form,
        'title': 'Добавить устройство',
        **_sidebar_stats(),
    })


@admin_required
def device_edit(request, pk):
    device = get_object_or_404(Device, pk=pk)
    form = DeviceForm(request.POST or None, instance=device)
    if form.is_valid():
        form.save()
        messages.success(request, 'Устройство обновлено.')
        return redirect('devices_list')
    return render(request, 'core/device_form.html', {
        'form': form,
        'device': device,
        'title': f'Редактировать: {device.name}',
        **_sidebar_stats(),
    })


@admin_required
@require_POST
def device_delete(request, pk):
    device = get_object_or_404(Device, pk=pk)
    name = device.name
    device.delete()
    messages.success(request, f'Устройство «{name}» удалено. Его токен больше не действителен.')
    return redirect('devices_list')


@csrf_exempt
@require_POST
def heart_rate_ingest(request):
    auth_header = request.headers.get('Authorization', '')
    token = auth_header[len('Bearer '):].strip() if auth_header.startswith('Bearer ') else ''
    device = Device.objects.filter(token=token, is_active=True).select_related('person').first() if token else None
    if device is None:
        return JsonResponse({'error': 'Unauthorized'}, status=401)

    try:
        payload = json.loads(request.body)
    except (ValueError, TypeError):
        return JsonResponse({'error': 'Некорректный JSON'}, status=400)

    if isinstance(payload, list):
        samples = payload
    elif 'bpm' in payload:
        samples = [payload]
    else:
        samples = payload.get('samples', [])
    saved = 0
    for sample in samples:
        recorded_at = parse_datetime(str(sample.get('recorded_at', '')))
        bpm = sample.get('bpm')
        if recorded_at is None or bpm is None:
            continue
        if timezone.is_naive(recorded_at):
            recorded_at = timezone.make_aware(recorded_at, timezone.utc)
        HeartRateReading.objects.update_or_create(
            person=device.person, recorded_at=recorded_at,
            defaults={'bpm': int(bpm), 'device': device, 'source': device.name},
        )
        saved += 1

    return JsonResponse({'saved': saved})


@csrf_exempt
def sse_decisions(request):
    auth_header = request.headers.get('Authorization', '')
    token_value = auth_header[len('Bearer '):].strip() if auth_header.startswith('Bearer ') else ''
    api_token = ApiToken.objects.filter(token=token_value, is_active=True).first() if token_value else None
    if api_token is None:
        return JsonResponse({'error': 'Unauthorized'}, status=401)

    room_id = request.GET.get('room_id')
    audit.log_event(
        AuditLogEntry.EVENT_EXTERNAL_REQUEST, 'sse_api', actor=api_token.name, request=request,
        description=f'Подключение к /api/decisions/stream/ (room_id={room_id or "все"})',
    )

    def generate():
        last_pk = RecognitionLog.objects.order_by('-pk').values_list('pk', flat=True).first() or 0
        yield ': connected\n\n'
        while True:
            qs = RecognitionLog.objects.filter(pk__gt=last_pk).order_by('pk').select_related('person')
            if room_id:
                qs = qs.filter(room_id=room_id)
            for log in qs:
                last_pk = log.pk
                yield f'data: {json.dumps(decision.from_log(log), ensure_ascii=False)}\n\n'
            time.sleep(1.0)

    response = StreamingHttpResponse(generate(), content_type='text/event-stream')
    response['Cache-Control'] = 'no-cache'
    response['X-Accel-Buffering'] = 'no'
    return response
