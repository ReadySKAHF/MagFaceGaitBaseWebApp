from django.db import migrations, models
import uuid


def _assign_unique_subject_uids(apps, schema_editor):
    Person = apps.get_model('core', 'Person')
    for person in Person.objects.all():
        Person.objects.filter(pk=person.pk).update(subject_uid=uuid.uuid4())


class Migration(migrations.Migration):

    dependencies = [
        ('core', '0011_recognitionlog_decision_and_more'),
    ]

    operations = [
        migrations.CreateModel(
            name='ApiToken',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('name', models.CharField(help_text='Например: Система контроля доступа проходной', max_length=255)),
                ('token', models.CharField(blank=True, editable=False, max_length=64, unique=True)),
                ('is_active', models.BooleanField(default=True)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
            ],
            options={
                'ordering': ['name'],
            },
        ),
        migrations.CreateModel(
            name='AuditLogEntry',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('event_type', models.CharField(choices=[('login_success', 'Успешный вход'), ('login_failed', 'Неуспешная попытка входа'), ('logout', 'Выход'), ('person_created', 'Регистрация субъекта'), ('person_deleted', 'Удаление субъекта'), ('config_changed', 'Изменение конфигурации'), ('sensor_lost', 'Потеря связи с сенсором'), ('sync_error', 'Ошибка синхронизации временных меток'), ('external_request', 'Запрос от внешней системы')], max_length=30)),
                ('source', models.CharField(help_text='Сервис/компонент: web, heart_rate_ingest, camera_thread...', max_length=100)),
                ('actor', models.CharField(blank=True, help_text='Имя учётной записи или внешнего клиента', max_length=150)),
                ('source_ip', models.GenericIPAddressField(blank=True, null=True)),
                ('description', models.TextField(blank=True)),
                ('occurred_at', models.DateTimeField(auto_now_add=True)),
            ],
            options={
                'verbose_name_plural': 'Audit log entries',
                'ordering': ['-occurred_at'],
            },
        ),
        migrations.AddField(
            model_name='gaittemplate',
            name='integrity_checksum',
            field=models.CharField(blank=True, editable=False, max_length=64),
        ),
        migrations.AddField(
            model_name='person',
            name='subject_uid',
            field=models.UUIDField(default=uuid.uuid4, editable=False, null=True),
        ),
        migrations.RunPython(_assign_unique_subject_uids, migrations.RunPython.noop),
        migrations.AlterField(
            model_name='person',
            name='subject_uid',
            field=models.UUIDField(default=uuid.uuid4, editable=False, unique=True),
        ),
        migrations.AddField(
            model_name='personphoto',
            name='integrity_checksum',
            field=models.CharField(blank=True, editable=False, max_length=64),
        ),
    ]
