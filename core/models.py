import secrets
import uuid

from django.conf import settings
from django.db import models
from django.utils import timezone
from pgvector.django import HnswIndex, VectorField


class Profile(models.Model):
    user = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name='profile')
    password_changed_at = models.DateTimeField(default=timezone.now)

    def __str__(self):
        return f'Профиль {self.user.username}'


MIN_GAIT_PASSES = 2
MIN_PHOTOS_RECOMMENDED = 10


class Person(models.Model):
    full_name = models.CharField(max_length=255)
    faculty = models.CharField(max_length=255, blank=True)
    group_number = models.CharField(max_length=50, blank=True)
    notes = models.TextField(blank=True)
    subject_uid = models.UUIDField(default=uuid.uuid4, editable=False, unique=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['full_name']

    def __str__(self):
        return self.full_name

    def primary_photo(self):
        return self.photos.first()

    def photo_count(self):
        return self.photos.count()

    def has_face_embedding(self):
        return self.photos.exclude(embedding=None).exists()

    def gait_pass_count(self):
        return self.gait_templates.count()

    def has_gait_template(self):
        return self.gait_templates.count() >= MIN_GAIT_PASSES


class PersonPhoto(models.Model):
    person = models.ForeignKey(Person, on_delete=models.CASCADE, related_name='photos')
    image = models.ImageField(upload_to='gallery/')
    embedding = VectorField(dimensions=512, null=True, blank=True)
    integrity_checksum = models.CharField(max_length=64, blank=True, editable=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
        indexes = [
            HnswIndex(
                name='personphoto_embedding_hnsw',
                fields=['embedding'],
                m=16,
                ef_construction=64,
                opclasses=['vector_cosine_ops'],
            ),
        ]

    def __str__(self):
        return f'{self.person.full_name} – фото {self.pk}'


class GaitTemplate(models.Model):
    person = models.ForeignKey(Person, on_delete=models.CASCADE, related_name='gait_templates')
    embedding = VectorField(dimensions=256, null=True, blank=True)
    confidence = models.FloatField(default=0.0, help_text='Качество трекинга скелета за проход (0..1)')
    integrity_checksum = models.CharField(max_length=64, blank=True, editable=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
        indexes = [
            HnswIndex(
                name='gaittemplate_embedding_hnsw',
                fields=['embedding'],
                m=16,
                ef_construction=64,
                opclasses=['vector_cosine_ops'],
            ),
        ]

    def __str__(self):
        return f'{self.person.full_name} – проход {self.pk}'


class IndividualNorm(models.Model):
    person = models.OneToOneField(Person, on_delete=models.CASCADE, related_name='individual_norm')
    physio_mean = models.FloatField(help_text='Средний BPM в состоянии покоя')
    physio_std = models.FloatField(default=0.0)
    affect_mean = models.FloatField(help_text='Средняя valence-оценка (core/affect_analysis.py)')
    affect_std = models.FloatField(default=0.0)
    kinematic_mean = models.JSONField(default=dict, help_text='{"speed":..,"cadence":..,"stride_length":..,"symmetry":..}')
    kinematic_std = models.JSONField(default=dict)
    centroid = models.JSONField(help_text='[physio_score, affect_score, kinematic_score] – среднее по калибровочным сэмплам')
    covariance = models.JSONField(help_text='3x3 ковариационная матрица той же тройки')
    sample_count = models.PositiveIntegerField(default=0)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f'Норма ПФС: {self.person.full_name}'


class Room(models.Model):
    name = models.CharField(max_length=255)
    description = models.CharField(max_length=255, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['name']

    def __str__(self):
        return self.name

    def camera_count(self):
        return self.cameras.count()


class Camera(models.Model):
    MODE_FACE = 'face'
    MODE_GAIT = 'gait'
    MODE_CHOICES = [(MODE_FACE, 'Лицо'), (MODE_GAIT, 'Походка')]

    room = models.ForeignKey(Room, on_delete=models.CASCADE, related_name='cameras')
    name = models.CharField(max_length=255)
    source = models.CharField(max_length=512, help_text='0 – вебкамера, или rtsp://... / http://...')
    mode = models.CharField(max_length=10, choices=MODE_CHOICES, default=MODE_FACE)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['name']

    def __str__(self):
        return self.name


class RecognitionLog(models.Model):
    room = models.ForeignKey(Room, on_delete=models.SET_NULL, null=True, blank=True, related_name='logs')
    camera = models.ForeignKey(Camera, on_delete=models.SET_NULL, null=True, blank=True, related_name='logs')
    person = models.ForeignKey(Person, on_delete=models.SET_NULL, null=True, blank=True, related_name='logs')
    snapshot = models.ImageField(upload_to='snapshots/')
    similarity_score = models.FloatField(default=0.0, help_text='Score канала лица (score_face)')
    score_id = models.FloatField(default=0.0, help_text='Итоговый score после слияния лицо+походка')
    channel_contribution = models.JSONField(default=dict, blank=True, help_text='{"face": w, "gait": w}')
    risk_score = models.FloatField(default=0.0)
    is_dangerous = models.BooleanField(default=False)
    mahalanobis_distance = models.FloatField(null=True, blank=True)
    state_category = models.CharField(max_length=20, blank=True, help_text='норма | аномальное')
    pfs_components = models.JSONField(default=dict, blank=True, help_text='{"physio_score","affect_score","kinematic_score"}')
    decision = models.CharField(max_length=10, blank=True, help_text='допуск | отказ')
    timestamp = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-timestamp']

    def __str__(self):
        name = self.person.full_name if self.person else 'Неизвестный'
        return f'{name} – {self.timestamp:%Y-%m-%d %H:%M:%S}'

    @property
    def is_known(self):
        return self.person is not None


class Device(models.Model):
    person = models.ForeignKey(Person, on_delete=models.CASCADE, related_name='devices')
    name = models.CharField(max_length=255, help_text='Например: Huawei Watch Fit 3')
    token = models.CharField(max_length=64, unique=True, editable=False, blank=True)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['person__full_name', 'name']

    def save(self, *args, **kwargs):
        if not self.token:
            self.token = secrets.token_hex(24)
        super().save(*args, **kwargs)

    def __str__(self):
        return f'{self.name} ({self.person.full_name})'


class HeartRateReading(models.Model):
    person = models.ForeignKey(Person, on_delete=models.CASCADE, related_name='heart_rate_readings')
    device = models.ForeignKey(Device, on_delete=models.SET_NULL, null=True, blank=True, related_name='readings')
    bpm = models.PositiveSmallIntegerField()
    recorded_at = models.DateTimeField()
    source = models.CharField(max_length=50, default='huawei_watch_fit')
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-recorded_at']
        constraints = [
            models.UniqueConstraint(fields=['person', 'recorded_at'], name='unique_person_reading_time'),
        ]

    def __str__(self):
        return f'{self.person.full_name} – {self.bpm} уд/мин ({self.recorded_at:%Y-%m-%d %H:%M:%S})'


class AuditLogEntry(models.Model):
    EVENT_LOGIN_SUCCESS = 'login_success'
    EVENT_LOGIN_FAILED = 'login_failed'
    EVENT_LOGOUT = 'logout'
    EVENT_PERSON_CREATED = 'person_created'
    EVENT_PERSON_DELETED = 'person_deleted'
    EVENT_CONFIG_CHANGED = 'config_changed'
    EVENT_SENSOR_LOST = 'sensor_lost'
    EVENT_SYNC_ERROR = 'sync_error'
    EVENT_EXTERNAL_REQUEST = 'external_request'
    EVENT_CHOICES = [
        (EVENT_LOGIN_SUCCESS, 'Успешный вход'),
        (EVENT_LOGIN_FAILED, 'Неуспешная попытка входа'),
        (EVENT_LOGOUT, 'Выход'),
        (EVENT_PERSON_CREATED, 'Регистрация субъекта'),
        (EVENT_PERSON_DELETED, 'Удаление субъекта'),
        (EVENT_CONFIG_CHANGED, 'Изменение конфигурации'),
        (EVENT_SENSOR_LOST, 'Потеря связи с сенсором'),
        (EVENT_SYNC_ERROR, 'Ошибка синхронизации временных меток'),
        (EVENT_EXTERNAL_REQUEST, 'Запрос от внешней системы'),
    ]

    event_type = models.CharField(max_length=30, choices=EVENT_CHOICES)
    source = models.CharField(max_length=100, help_text='Сервис/компонент: web, heart_rate_ingest, camera_thread...')
    actor = models.CharField(max_length=150, blank=True, help_text='Имя учётной записи или внешнего клиента')
    source_ip = models.GenericIPAddressField(null=True, blank=True)
    description = models.TextField(blank=True)
    occurred_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-occurred_at']
        verbose_name_plural = 'Audit log entries'

    def __str__(self):
        return f'{self.get_event_type_display()} – {self.actor or "?"} ({self.occurred_at:%Y-%m-%d %H:%M:%S})'


class ApiToken(models.Model):
    name = models.CharField(max_length=255, help_text='Например: Система контроля доступа проходной')
    token = models.CharField(max_length=64, unique=True, editable=False, blank=True)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['name']

    def save(self, *args, **kwargs):
        if not self.token:
            self.token = secrets.token_hex(24)
        super().save(*args, **kwargs)

    def __str__(self):
        return self.name
