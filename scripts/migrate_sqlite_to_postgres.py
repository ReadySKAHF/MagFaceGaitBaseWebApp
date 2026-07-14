import os
import pickle
import sqlite3
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'uniface_django.settings')

import django
django.setup()

from django.db import connection

SQLITE_PATH = BASE_DIR / 'db.sqlite3'


def _vector_literal(pickled_bytes: bytes) -> str:
    import numpy as np
    emb = pickle.loads(pickled_bytes)
    return '[' + ','.join(f'{v:.8f}' for v in np.asarray(emb, dtype='float32')) + ']'


def _reset_sequence(cur, table: str, id_column: str = 'id'):
    cur.execute(
        f"SELECT setval(pg_get_serial_sequence(%s, %s), "
        f"COALESCE((SELECT MAX({id_column}) FROM {table}), 1), "
        f"(SELECT MAX({id_column}) FROM {table}) IS NOT NULL)",
        (table, id_column),
    )


def main():
    if not SQLITE_PATH.exists():
        print(f'Не найден {SQLITE_PATH} – переносить нечего.')
        return

    src = sqlite3.connect(str(SQLITE_PATH))
    src.row_factory = sqlite3.Row
    scur = src.cursor()

    with connection.cursor() as dcur:
        scur.execute('SELECT * FROM auth_user')
        users = scur.fetchall()
        for u in users:
            dcur.execute("""
                INSERT INTO auth_user (id, password, last_login, is_superuser, username,
                    first_name, last_name, email, is_staff, is_active, date_joined)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (id) DO NOTHING
            """, (u['id'], u['password'], u['last_login'], bool(u['is_superuser']), u['username'],
                  u['first_name'], u['last_name'], u['email'], bool(u['is_staff']), bool(u['is_active']),
                  u['date_joined']))
        _reset_sequence(dcur, 'auth_user')
        print(f'auth_user: {len(users)}')

        scur.execute('SELECT * FROM core_profile')
        profiles = scur.fetchall()
        for p in profiles:
            dcur.execute("""
                INSERT INTO core_profile (id, password_changed_at, user_id)
                VALUES (%s,%s,%s) ON CONFLICT (id) DO NOTHING
            """, (p['id'], p['password_changed_at'], p['user_id']))
        _reset_sequence(dcur, 'core_profile')
        print(f'core_profile: {len(profiles)}')

        scur.execute("""
            SELECT ug.user_id, g.name FROM auth_user_groups ug
            JOIN auth_group g ON g.id = ug.group_id
        """)
        links = scur.fetchall()
        for link in links:
            dcur.execute("""
                INSERT INTO auth_user_groups (user_id, group_id)
                SELECT %s, id FROM auth_group WHERE name = %s
                ON CONFLICT DO NOTHING
            """, (link['user_id'], link['name']))
        print(f'auth_user_groups: {len(links)}')

        scur.execute('SELECT * FROM core_person')
        persons = scur.fetchall()
        for p in persons:
            dcur.execute("""
                INSERT INTO core_person (id, full_name, faculty, group_number, notes, created_at)
                VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING
            """, (p['id'], p['full_name'], p['faculty'], p['group_number'], p['notes'], p['created_at']))
        _reset_sequence(dcur, 'core_person')
        print(f'core_person: {len(persons)}')

        scur.execute('SELECT * FROM core_room')
        rooms = scur.fetchall()
        for r in rooms:
            dcur.execute("""
                INSERT INTO core_room (id, name, description, created_at)
                VALUES (%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING
            """, (r['id'], r['name'], r['description'], r['created_at']))
        _reset_sequence(dcur, 'core_room')
        print(f'core_room: {len(rooms)}')

        scur.execute('SELECT * FROM core_camera')
        cameras = scur.fetchall()
        for c in cameras:
            dcur.execute("""
                INSERT INTO core_camera (id, name, source, mode, is_active, created_at, room_id)
                VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING
            """, (c['id'], c['name'], c['source'], c['mode'], bool(c['is_active']), c['created_at'], c['room_id']))
        _reset_sequence(dcur, 'core_camera')
        print(f'core_camera: {len(cameras)}')

        scur.execute('SELECT * FROM core_personphoto')
        photos = scur.fetchall()
        for ph in photos:
            vec = _vector_literal(ph['embedding']) if ph['embedding'] is not None else None
            dcur.execute("""
                INSERT INTO core_personphoto (id, image, embedding, created_at, person_id)
                VALUES (%s,%s,%s::vector,%s,%s) ON CONFLICT (id) DO NOTHING
            """, (ph['id'], ph['image'], vec, ph['created_at'], ph['person_id']))
        _reset_sequence(dcur, 'core_personphoto')
        print(f'core_personphoto: {len(photos)}')

        scur.execute('SELECT * FROM core_device')
        devices = scur.fetchall()
        for d in devices:
            dcur.execute("""
                INSERT INTO core_device (id, name, token, is_active, created_at, person_id)
                VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING
            """, (d['id'], d['name'], d['token'], bool(d['is_active']), d['created_at'], d['person_id']))
        _reset_sequence(dcur, 'core_device')
        print(f'core_device: {len(devices)}')

        scur.execute('SELECT * FROM core_recognitionlog')
        logs = scur.fetchall()
        for lg in logs:
            dcur.execute("""
                INSERT INTO core_recognitionlog
                    (id, snapshot, similarity_score, risk_score, is_dangerous, timestamp,
                     camera_id, person_id, room_id)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING
            """, (lg['id'], lg['snapshot'], lg['similarity_score'], lg['risk_score'],
                  bool(lg['is_dangerous']), lg['timestamp'], lg['camera_id'], lg['person_id'],
                  lg['room_id']))
        _reset_sequence(dcur, 'core_recognitionlog')
        print(f'core_recognitionlog: {len(logs)}')

        scur.execute('SELECT * FROM core_heartratereading')
        readings = scur.fetchall()
        for hr in readings:
            dcur.execute("""
                INSERT INTO core_heartratereading (id, bpm, recorded_at, source, created_at, device_id, person_id)
                VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (id) DO NOTHING
            """, (hr['id'], hr['bpm'], hr['recorded_at'], hr['source'], hr['created_at'],
                  hr['device_id'], hr['person_id']))
        _reset_sequence(dcur, 'core_heartratereading')
        print(f'core_heartratereading: {len(readings)}')

    src.close()
    print('Готово.')


if __name__ == '__main__':
    main()
