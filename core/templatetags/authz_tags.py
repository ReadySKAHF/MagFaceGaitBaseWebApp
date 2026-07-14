from django import template

from core.authz import is_admin as _is_admin

register = template.Library()


@register.filter(name='is_admin')
def is_admin(user):
    return _is_admin(user)
