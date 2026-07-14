from django.contrib.auth.models import Group
from django.db.models.signals import post_save
from django.dispatch import receiver

from .authz import ADMIN_GROUP, ANALYST_GROUP


@receiver(post_save, sender='auth.User')
def create_profile(sender, instance, created, **kwargs):
    if created:
        from .models import Profile
        Profile.objects.get_or_create(user=instance)


def create_default_groups(sender, **kwargs):
    Group.objects.get_or_create(name=ADMIN_GROUP)
    Group.objects.get_or_create(name=ANALYST_GROUP)
