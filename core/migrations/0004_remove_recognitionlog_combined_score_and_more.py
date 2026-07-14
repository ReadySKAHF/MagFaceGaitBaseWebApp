
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('core', '0003_room_camera_mode'),
    ]

    operations = [
        migrations.RemoveField(
            model_name='recognitionlog',
            name='combined_score',
        ),
        migrations.RemoveField(
            model_name='recognitionlog',
            name='gait_score',
        ),
        migrations.AddField(
            model_name='recognitionlog',
            name='is_dangerous',
            field=models.BooleanField(default=False),
        ),
        migrations.AddField(
            model_name='recognitionlog',
            name='risk_score',
            field=models.FloatField(default=0.0),
        ),
        migrations.DeleteModel(
            name='GaitSample',
        ),
    ]
