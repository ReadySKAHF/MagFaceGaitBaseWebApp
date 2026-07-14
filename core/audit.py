import logging

from django.contrib.auth.signals import user_logged_in, user_logged_out, user_login_failed
from django.dispatch import receiver

logger = logging.getLogger(__name__)


def _client_ip(request):
    if request is None:
        return None
    forwarded = request.META.get('HTTP_X_FORWARDED_FOR')
    if forwarded:
        return forwarded.split(',')[0].strip()
    return request.META.get('REMOTE_ADDR')


def log_event(event_type: str, source: str, actor: str = '', request=None, description: str = ''):
    from .models import AuditLogEntry
    try:
        AuditLogEntry.objects.create(
            event_type=event_type,
            source=source,
            actor=actor,
            source_ip=_client_ip(request),
            description=description,
        )
    except Exception:
        logger.exception('Не удалось записать событие аудита: %s/%s', source, event_type)


@receiver(user_logged_in)
def _on_login(sender, request, user, **kwargs):
    from .models import AuditLogEntry
    log_event(AuditLogEntry.EVENT_LOGIN_SUCCESS, 'web', actor=user.get_username(), request=request)


@receiver(user_logged_out)
def _on_logout(sender, request, user, **kwargs):
    from .models import AuditLogEntry
    log_event(AuditLogEntry.EVENT_LOGOUT, 'web', actor=user.get_username() if user else '', request=request)


@receiver(user_login_failed)
def _on_login_failed(sender, credentials, request=None, **kwargs):
    from .models import AuditLogEntry
    log_event(
        AuditLogEntry.EVENT_LOGIN_FAILED, 'web',
        actor=credentials.get('username', ''), request=request,
    )
