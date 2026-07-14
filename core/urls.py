from django.contrib.auth import views as auth_views
from django.urls import path
from . import views
from .auth_views import PasswordChangeView

urlpatterns = [
    path('login/', auth_views.LoginView.as_view(template_name='core/login.html'), name='login'),
    path('logout/', auth_views.LogoutView.as_view(), name='logout'),
    path('password-change/', PasswordChangeView.as_view(), name='password_change'),

    path('', views.persons_list, name='persons_list'),
    path('persons/', views.persons_list, name='persons_list'),
    path('persons/add/', views.person_add, name='person_add'),
    path('persons/<int:pk>/edit/', views.person_edit, name='person_edit'),
    path('persons/<int:pk>/delete/', views.person_delete, name='person_delete'),
    path('persons/<int:pk>/webcam/', views.webcam_capture, name='webcam_capture'),
    path('persons/<int:pk>/photo-upload/', views.photo_upload, name='photo_upload'),
    path('persons/<int:pk>/gait-capture/', views.gait_capture, name='gait_capture'),
    path('persons/<int:pk>/norm-capture/', views.norm_capture, name='norm_capture'),

    path('photos/<int:pk>/delete/', views.photo_delete, name='photo_delete'),
    path('gait-templates/<int:pk>/delete/', views.gait_template_delete, name='gait_template_delete'),

    path('rooms/', views.rooms_list, name='rooms_list'),
    path('rooms/add/', views.room_add, name='room_add'),
    path('rooms/<int:pk>/edit/', views.room_edit, name='room_edit'),
    path('rooms/<int:pk>/delete/', views.room_delete, name='room_delete'),
    path('rooms/<int:pk>/', views.room_detail, name='room_detail'),
    path('rooms/<int:room_id>/log/', views.room_log_ajax, name='room_log_ajax'),

    path('cameras/', views.cameras_list, name='cameras_list'),
    path('cameras/add/', views.camera_add, name='camera_add'),
    path('cameras/<int:pk>/edit/', views.camera_edit, name='camera_edit'),
    path('cameras/<int:pk>/delete/', views.camera_delete, name='camera_delete'),
    path('cameras/<int:pk>/test/', views.camera_test, name='camera_test'),

    path('stream/<int:camera_id>/', views.stream_page, name='stream'),
    path('stream/<int:camera_id>/feed/', views.mjpeg_stream, name='mjpeg_stream'),
    path('stream/<int:camera_id>/log/', views.stream_log_ajax, name='stream_log_ajax'),

    path('log/', views.log_list, name='log_list'),
    path('audit-log/', views.audit_log_list, name='audit_log_list'),
    path('settings/', views.app_settings, name='settings'),

    path('devices/', views.devices_list, name='devices_list'),
    path('devices/add/', views.device_add, name='device_add'),
    path('devices/<int:pk>/edit/', views.device_edit, name='device_edit'),
    path('devices/<int:pk>/delete/', views.device_delete, name='device_delete'),

    path('api/heart-rate/ingest/', views.heart_rate_ingest, name='heart_rate_ingest'),
    path('api/decisions/stream/', views.sse_decisions, name='sse_decisions'),
]
