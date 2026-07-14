# PostgreSQL для UniFace: pgvector (образ pgvector/pgvector) + pgaudit
# (пакет из штатного PGDG apt-репозитория, который уже настроен в базовом
# образе) + pgcrypto (входит в contrib, доустанавливать не нужно).
# Информационное обеспечение по ТЗ, п.3.2: "PostgreSQL + pgcrypto + pgaudit",
# формат эмбеддингов — pgvector с индексацией по косинусному сходству.
FROM pgvector/pgvector:pg17

RUN apt-get update \
    && apt-get install -y --no-install-recommends postgresql-17-pgaudit \
    && rm -rf /var/lib/apt/lists/*
