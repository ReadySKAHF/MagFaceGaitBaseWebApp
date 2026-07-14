import time

from django.conf import settings
from django.contrib import messages
from django.contrib.auth import logout
from django.contrib.auth.views import redirect_to_login
from django.shortcuts import redirect
from django.urls import reverse
from django.utils import timezone


class IdleTimeoutMiddleware:

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if request.user.is_authenticated:
            timeout_seconds = getattr(settings, 'SESSION_IDLE_TIMEOUT_MINUTES', 15) * 60
            now = time.time()
            last_activity = request.session.get('last_activity')
            if last_activity is not None and now - last_activity > timeout_seconds:
                logout(request)
                messages.info(request, 'Сессия завершена из-за бездействия.')
                return redirect_to_login(request.get_full_path())
            request.session['last_activity'] = now
        return self.get_response(request)


class PasswordExpiryMiddleware:

    _EXEMPT_URL_NAMES = ('password_change', 'login', 'logout')

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        user = request.user
        if user.is_authenticated and request.path not in self._exempt_paths():
            profile = getattr(user, 'profile', None)
            if profile is not None:
                max_age_days = getattr(settings, 'PASSWORD_MAX_AGE_DAYS', 90)
                age_days = (timezone.now() - profile.password_changed_at).days
                if age_days > max_age_days:
                    messages.warning(request, 'Пароль просрочен, необходимо сменить его перед продолжением работы.')
                    return redirect('password_change')
        return self.get_response(request)

    def _exempt_paths(self):
        return {reverse(name) for name in self._EXEMPT_URL_NAMES}
