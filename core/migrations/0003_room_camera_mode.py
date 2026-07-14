from django.db import migrations, models
import django.db.models.deletion


def create_default_room(apps, schema_editor):
    Camera = apps.get_model('core', 'Camera')
    Room = apps.get_model('core', 'Room')
    if Camera.objects.filter(room__isnull=True).exists():
        default_room, _ = Room.objects.get_or_create(name='Комната по умолчанию')
        Camera.objects.filter(room__isnull=True).update(room=default_room)


def noop(apps, schema_editor):
    pass


class Migration(migrations.Migration):

    dependencies = [
        ('core', '0002_recognitionlog_combined_score_and_more'),
    ]

    operations = [
        migrations.CreateModel(
            name='Room',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('name', models.CharField(max_length=255)),
                ('description', models.CharField(blank=True, max_length=255)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
            ],
            options={
                'ordering': ['name'],
            },
        ),
        migrations.AddField(
            model_name='camera',
            name='mode',
            field=models.CharField(choices=[('face', 'Лицо'), ('gait', 'Походка')], default='face', max_length=10),
        ),
        migrations.AddField(
            model_name='camera',
            name='room',
            field=models.ForeignKey(null=True, on_delete=django.db.models.deletion.CASCADE, related_name='cameras', to='core.room'),
        ),
        migrations.AddField(
            model_name='recognitionlog',
            name='room',
            field=models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name='logs', to='core.room'),
        ),
        migrations.RunPython(create_default_room, noop),
        migrations.AlterField(
            model_name='camera',
            name='room',
            field=models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name='cameras', to='core.room'),
        ),
    ]
