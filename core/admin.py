from django.contrib import admin
from .models import (
    ApiToken, AuditLogEntry, Person, PersonPhoto, GaitTemplate, IndividualNorm,
    Room, Camera, RecognitionLog, Device, HeartRateReading,
)


@admin.register(Room)
class RoomAdmin(admin.ModelAdmin):
    list_display = ['name', 'camera_count', 'created_at']


@admin.register(Person)
class PersonAdmin(admin.ModelAdmin):
    list_display = ['full_name', 'faculty', 'group_number', 'photo_count', 'created_at']
    search_fields = ['full_name', 'faculty', 'group_number']


@admin.register(PersonPhoto)
class PersonPhotoAdmin(admin.ModelAdmin):
    list_display = ['person', 'created_at']
    list_filter = ['person']


@admin.register(GaitTemplate)
class GaitTemplateAdmin(admin.ModelAdmin):
    list_display = ['person', 'confidence', 'created_at']
    list_filter = ['person']


@admin.register(IndividualNorm)
class IndividualNormAdmin(admin.ModelAdmin):
    list_display = ['person', 'physio_mean', 'affect_mean', 'sample_count', 'updated_at']


@admin.register(Camera)
class CameraAdmin(admin.ModelAdmin):
    list_display = ['name', 'room', 'mode', 'source', 'is_active', 'created_at']
    list_filter = ['room', 'mode', 'is_active']


@admin.register(RecognitionLog)
class RecognitionLogAdmin(admin.ModelAdmin):
    list_display = ['timestamp', 'room', 'person', 'camera', 'similarity_score', 'score_id', 'state_category', 'decision', 'risk_score', 'is_dangerous']
    list_filter = ['room', 'camera', 'person', 'is_dangerous', 'state_category', 'decision']
    date_hierarchy = 'timestamp'


@admin.register(Device)
class DeviceAdmin(admin.ModelAdmin):
    list_display = ['name', 'person', 'token', 'is_active', 'created_at']
    list_filter = ['person', 'is_active']
    readonly_fields = ['token']


@admin.register(HeartRateReading)
class HeartRateReadingAdmin(admin.ModelAdmin):
    list_display = ['person', 'bpm', 'recorded_at', 'source', 'device']
    list_filter = ['person', 'source']
    date_hierarchy = 'recorded_at'


@admin.register(AuditLogEntry)
class AuditLogEntryAdmin(admin.ModelAdmin):
    list_display = ['occurred_at', 'event_type', 'source', 'actor', 'source_ip']
    list_filter = ['event_type', 'source']
    date_hierarchy = 'occurred_at'
    readonly_fields = [f.name for f in AuditLogEntry._meta.fields]

    def has_change_permission(self, request, obj=None):
        return False


@admin.register(ApiToken)
class ApiTokenAdmin(admin.ModelAdmin):
    list_display = ['name', 'token', 'is_active', 'created_at']
    readonly_fields = ['token']
