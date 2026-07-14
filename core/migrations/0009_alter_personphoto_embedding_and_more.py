from django.db import migrations
import pgvector.django.indexes
import pgvector.django.vector
from pgvector.django import VectorExtension


class Migration(migrations.Migration):

    dependencies = [
        ('core', '0008_backfill_profiles'),
    ]

    operations = [
        VectorExtension(),
        migrations.RunSQL(
            'CREATE EXTENSION IF NOT EXISTS pgcrypto;',
            reverse_sql=migrations.RunSQL.noop,
        ),
        migrations.RemoveField(
            model_name='personphoto',
            name='embedding',
        ),
        migrations.AddField(
            model_name='personphoto',
            name='embedding',
            field=pgvector.django.vector.VectorField(blank=True, dimensions=512, null=True),
        ),
        migrations.AddIndex(
            model_name='personphoto',
            index=pgvector.django.indexes.HnswIndex(ef_construction=64, fields=['embedding'], m=16, name='personphoto_embedding_hnsw', opclasses=['vector_cosine_ops']),
        ),
    ]
