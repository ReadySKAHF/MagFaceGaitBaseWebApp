from functools import wraps

from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied

ADMIN_GROUP = 'Администратор'
ANALYST_GROUP = 'Аналитик'


def is_admin(user) -> bool:
    if not getattr(user, 'is_authenticated', False):
        return False
    return user.is_superuser or user.groups.filter(name=ADMIN_GROUP).exists()


def admin_required(view_func):
    @wraps(view_func)
    @login_required
    def _wrapped(request, *args, **kwargs):
        if not is_admin(request.user):
            raise PermissionDenied('Требуются права администратора.')
        return view_func(request, *args, **kwargs)
    return _wrapped
