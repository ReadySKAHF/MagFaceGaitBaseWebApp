import hashlib

import numpy as np
from django.db.models.signals import pre_save
from django.dispatch import receiver


def compute_checksum(person_id, embedding) -> str:
    payload = f'{person_id}|'.encode()
    if embedding is not None:
        payload += np.asarray(embedding, dtype=np.float32).tobytes()
    return hashlib.sha256(payload).hexdigest()


def _apply_checksum(instance):
    instance.integrity_checksum = compute_checksum(instance.person_id, instance.embedding)


@receiver(pre_save, sender='core.PersonPhoto')
def _checksum_personphoto(sender, instance, **kwargs):
    _apply_checksum(instance)


@receiver(pre_save, sender='core.GaitTemplate')
def _checksum_gaittemplate(sender, instance, **kwargs):
    _apply_checksum(instance)
