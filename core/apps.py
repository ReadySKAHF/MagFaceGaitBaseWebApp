from django.apps import AppConfig
from django.db.models.signals import post_migrate


class CoreConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'core'

    def ready(self):
        import cv2
        cv2.setNumThreads(1)

        from . import signals
        post_migrate.connect(signals.create_default_groups, sender=self)

        from . import audit
        from . import integrity
