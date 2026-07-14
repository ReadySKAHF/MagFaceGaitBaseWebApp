
from django.db import migrations, models
import django.db.models.deletion
import pgvector.django.indexes
import pgvector.django.vector


class Migration(migrations.Migration):

    dependencies = [
        ('core', '0009_alter_personphoto_embedding_and_more'),
    ]

    operations = [
        migrations.AddField(
            model_name='recognitionlog',
            name='channel_contribution',
            field=models.JSONField(blank=True, default=dict, help_text='{"face": w, "gait": w}'),
        ),
        migrations.AddField(
            model_name='recognitionlog',
            name='score_id',
            field=models.FloatField(default=0.0, help_text='Итоговый score после слияния лицо+походка'),
        ),
        migrations.AlterField(
            model_name='recognitionlog',
            name='similarity_score',
            field=models.FloatField(default=0.0, help_text='Score канала лица (score_face)'),
        ),
        migrations.CreateModel(
            name='GaitTemplate',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('embedding', pgvector.django.vector.VectorField(blank=True, dimensions=256, null=True)),
                ('confidence', models.FloatField(default=0.0, help_text='Качество трекинга скелета за проход (0..1)')),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('person', models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name='gait_templates', to='core.person')),
            ],
            options={
                'ordering': ['-created_at'],
                'indexes': [pgvector.django.indexes.HnswIndex(ef_construction=64, fields=['embedding'], m=16, name='gaittemplate_embedding_hnsw', opclasses=['vector_cosine_ops'])],
            },
        ),
    ]
