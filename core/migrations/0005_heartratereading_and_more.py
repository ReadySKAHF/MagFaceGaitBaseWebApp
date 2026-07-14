
from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):

    dependencies = [
        ('core', '0004_remove_recognitionlog_combined_score_and_more'),
    ]

    operations = [
        migrations.CreateModel(
            name='HeartRateReading',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('bpm', models.PositiveSmallIntegerField()),
                ('recorded_at', models.DateTimeField()),
                ('source', models.CharField(default='huawei_watch_fit', max_length=50)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('person', models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name='heart_rate_readings', to='core.person')),
            ],
            options={
                'ordering': ['-recorded_at'],
            },
        ),
        migrations.AddConstraint(
            model_name='heartratereading',
            constraint=models.UniqueConstraint(fields=('person', 'recorded_at'), name='unique_person_reading_time'),
        ),
    ]
