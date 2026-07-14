from django.contrib import messages
from django.contrib.auth.views import PasswordChangeView as _PasswordChangeView
from django.urls import reverse_lazy
from django.utils import timezone

from .models import Profile


class PasswordChangeView(_PasswordChangeView):
    template_name = 'core/password_change.html'
    success_url = reverse_lazy('rooms_list')

    def form_valid(self, form):
        response = super().form_valid(form)
        Profile.objects.update_or_create(
            user=self.request.user,
            defaults={'password_changed_at': timezone.now()},
        )
        messages.success(self.request, 'Пароль изменён.')
        return response
