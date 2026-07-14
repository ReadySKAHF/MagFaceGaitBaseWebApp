
from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):

    dependencies = [
        ('core', '0010_recognitionlog_channel_contribution_and_more'),
    ]

    operations = [
        migrations.AddField(
            model_name='recognitionlog',
            name='decision',
            field=models.CharField(blank=True, help_text='допуск | отказ', max_length=10),
        ),
        migrations.AddField(
            model_name='recognitionlog',
            name='mahalanobis_distance',
            field=models.FloatField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name='recognitionlog',
            name='pfs_components',
            field=models.JSONField(blank=True, default=dict, help_text='{"physio_score","affect_score","kinematic_score"}'),
        ),
        migrations.AddField(
            model_name='recognitionlog',
            name='state_category',
            field=models.CharField(blank=True, help_text='норма | аномальное', max_length=20),
        ),
        migrations.CreateModel(
            name='IndividualNorm',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('physio_mean', models.FloatField(help_text='Средний BPM в состоянии покоя')),
                ('physio_std', models.FloatField(default=0.0)),
                ('affect_mean', models.FloatField(help_text='Средняя valence-оценка (core/affect_analysis.py)')),
                ('affect_std', models.FloatField(default=0.0)),
                ('kinematic_mean', models.JSONField(default=dict, help_text='{"speed":..,"cadence":..,"stride_length":..,"symmetry":..}')),
                ('kinematic_std', models.JSONField(default=dict)),
                ('centroid', models.JSONField(help_text='[physio_score, affect_score, kinematic_score] – среднее по калибровочным сэмплам')),
                ('covariance', models.JSONField(help_text='3x3 ковариационная матрица той же тройки')),
                ('sample_count', models.PositiveIntegerField(default=0)),
                ('updated_at', models.DateTimeField(auto_now=True)),
                ('person', models.OneToOneField(on_delete=django.db.models.deletion.CASCADE, related_name='individual_norm', to='core.person')),
            ],
        ),
    ]
