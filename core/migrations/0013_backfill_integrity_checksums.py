from django.db import migrations


def backfill(apps, schema_editor):
    from core.integrity import compute_checksum
    PersonPhoto = apps.get_model('core', 'PersonPhoto')
    GaitTemplate = apps.get_model('core', 'GaitTemplate')
    for model in (PersonPhoto, GaitTemplate):
        for row in model.objects.all():
            checksum = compute_checksum(row.person_id, row.embedding)
            model.objects.filter(pk=row.pk).update(integrity_checksum=checksum)


def noop_reverse(apps, schema_editor):
    pass


class Migration(migrations.Migration):

    dependencies = [
        ('core', '0012_apitoken_auditlogentry_and_more'),
    ]

    operations = [
        migrations.RunPython(backfill, noop_reverse),
    ]
