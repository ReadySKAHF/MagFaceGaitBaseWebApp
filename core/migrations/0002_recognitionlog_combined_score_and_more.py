
from django.db import migrations, models
import django.db.models.deletion


class Migration(migrations.Migration):

    dependencies = [
        ('core', '0001_initial'),
    ]

    operations = [
        migrations.AddField(
            model_name='recognitionlog',
            name='combined_score',
            field=models.FloatField(default=0.0),
        ),
        migrations.AddField(
            model_name='recognitionlog',
            name='gait_score',
            field=models.FloatField(default=0.0),
        ),
        migrations.CreateModel(
            name='GaitSample',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('embedding', models.BinaryField(blank=True, null=True)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('person', models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name='gait_samples', to='core.person')),
            ],
            options={
                'ordering': ['-created_at'],
            },
        ),
    ]
